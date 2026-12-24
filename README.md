# Progressive Secret Image Sharing (PSS-DRDHEI)

A reproducible, research-oriented implementation of **progressive secret image sharing with reversible data hiding in encrypted images**, inspired by the PSS-DRDHEI paper.

> **Important academic note:** this repository is a **reproduction plus project extensions**. The paper's two neural networks are included as optional backends: an RCAN predictor trained here on BOSSbase with the paper's settings (the authors' weights are not public), and GICA loaded from public pretrained PyTorch weights. Neither is a byte-for-byte copy of the authors' models. The deterministic integer/Telea path remains the default and needs no PyTorch. The substitutions and extensions are documented in [`SPEC.md`](SPEC.md) and [`DEVIATIONS.md`](DEVIATIONS.md).

## At a glance

| Item | Current implementation |
|---|---|
| Threshold scheme | Any `(r, n)` with `2 ≤ r ≤ n ≤ 255` over GF(2⁸); `(3, 4)` is the default |
| Image format | 8-bit grayscale, normalized to 512 × 512 |
| Progressive outputs | LR preview, masked image, exact original |
| Sensitive region | Manual, texture-, edge- or saliency-adaptive MSA rectangle |
| Predictors | Bilinear, edge-directed, MED, RCAN-style fixed-point ablation, integer two-pass, trained RCAN and RCAN two-pass networks (optional, PyTorch or ONNX Runtime), and automatic best-predictor selection |
| Inpainting backends | Telea baseline, deterministic contextual multi-scale fallback, pretrained GICA (optional, PyTorch) and pretrained LaMa (optional, ONNX Runtime) |
| Receiver safeguards | Predictor ID in every share, keyed self-check of the rebuilt image, and a rounding guard that makes RCAN exact across CPU and GPU |
| Data hiding | Independent payload embedding with CRC validation |
| Integrity | Keyed BLAKE2s share tags and invalid-share rejection |
| Resilience extension | Masked/original recovery from any r valid shares |
| Interfaces | FastAPI + React/Vite dashboard and Streamlit fallback |
| Evaluation | E1–E22 CSV experiments and generated reports on eight bundled images; E23–E33 neural-network and compression experiments run on a GPU notebook and a laptop |

## Why this project matters

The project addresses a practical security problem: how to split a sensitive image into multiple noise-like shares while allowing different recovery levels depending on the number of available shares and keys.

The implementation demonstrates three progressive states:

1. **Stage 1:** any r valid shares recover a low-resolution preview.
2. **Stage 2:** any r valid shares recover the full masked image.
3. **Stage 3:** any r valid shares recover the exact original when the protected MSA payload and required key are available.

The project then extends the baseline with content-aware protection, compression-aware prediction, recovery after one damaged or missing share, and a configurable `(r, n)` threshold. The paper's `(3, 4)` scheme is the default, so every `r` above means three.

## Research contribution

### Baseline reproduction

- MSA extraction and protected storage.
- Telea inpainting as a deterministic baseline, plus a contextual multi-scale GICA-inspired fallback.
- 2×2 low-resolution sampling.
- Integer prediction and residual coding.
- Huffman compression.
- GF(2⁸) threshold sharing.
- Redundant-pixel expansion and embedding.
- Independent data-hider payload extraction.
- Exact progressive recovery.

### Project extensions

1. **Adaptive MSA selection**
   - `manual`: use the selected rectangle.
   - `auto_texture`: select the highest local-variance window.
   - `auto_edge`: select the strongest Sobel-gradient window.
   - `auto_saliency`: select the highest-scoring window on a deterministic Itti-Koch saliency map.
   - E12 scores every automatic window against a hand annotation (`data/reference_msa.json`) with IoU.
     Saliency captures 1.8x more of each image's saliency than the annotated box, yet overlaps it on
     none of the eight images - it finds what is visually prominent, which is not what is sensitive.

2. **Automatic predictor selection**
   - Evaluate bilinear, edge-directed, and MED.
   - Select the shortest compressed residual stream.
   - Report the candidate bit lengths and mean absolute residuals.

3. **Paper-aligned fidelity track**
   - `contextual` inpainting provides deterministic coarse-to-fine context propagation and
     Navier–Stokes refinement as a stronger GICA-inspired fallback.
   - `rcan_style` provides fixed-point residual refinement as an RCAN-style predictor ablation.
   - Both modes preserve exact recovery because sender and receiver use the same deterministic
     implementation and retain the residual losslessly.

4. **Tamper-aware resilient recovery**
   - Verify every share before recovery.
   - Exclude invalid or unavailable shares.
   - Recover from the first valid subset of r shares.
   - Reject recovery when fewer than r valid shares remain.

5. **Configurable (r, n) threshold**
   - `owner_encode(..., r=, n=)` accepts any `2 <= r <= n`; the dashboard exposes the pair.
   - Evaluation points are drawn per share count, so share `i` of a pair is always read at
     `K + i` and a withheld share cannot shift the interpolation of the shares supplied.
   - Free embedding room is unchanged by both parameters: each share carries exactly one
     Shamir row of each stream, and the random coefficients never leave the owner. E19
     measures a 0.000000 bpp shift across six schemes.
   - Total storage is the only cost that scales with `n`.

6. **Measured, not quoted, security and complexity claims**
   - E9 enumerates the 256 coefficient tuples that `r - 1` shares really leave and shows the
     `r`-th share collapses them to one.
   - E6 times every owner phase and recovery stage, then fits the paper's `O(n)` and
     `O(n log2 n)` models to a 128/256/512 pixel sweep.

7. **Capacity measured as an envelope over the protected area**
   - Eq. 15 allows 7 bits per share pixel; E7 re-encodes every image at eleven protected
     areas and reports the MSA stream, the residual stream and the remaining free room.
   - Each protected pixel costs about 4 bits of room, because the MSA stream is pair-shared
     like every other stream - the measured mean is 4.00 bits.
   - Averaged over the eight images, free room stays above the paper's 5 bpp mark for every
     swept area up to 10 % of the image and is gone by 20 %, and no swept area was large
     enough to refuse the encoding.
   - The dashboard measures the same envelope on the uploaded image
     (`POST /api/analysis/capacity`), so the trade-off is demonstrated live, not quoted.

8. **Damaged-share robustness sweep**
   - E13 damages one share. E20 damages **every** subset of up to n-1 shares, so the point where
     recovery actually stops is measured: with 3-of-4, two damaged shares already leave too few
     that pass the tag check.
   - Tampers are separated by whether they reach the bytes the tag covers. Every in-scope tamper
     was detected; the ones that slipped through edited pixels the receiver never reads, and
     Stage 3 stayed byte-exact for all of them.
   - The integrity tag is an 8-byte (64-bit) keyed BLAKE2s digest. It was 4 bytes, where a
     chosen-message collision needed only ~2^16 attempts; at 8 bytes a blind guess succeeds with
     probability 2^-64 and a collision search needs ~2^32 attempts. E20 measures the blind-guess rate.
   - The dashboard runs the same sweep on the live job (`POST /api/analysis/robustness`).

9. **Batch evaluation in the shape of the paper's tables**
   - `pss/batch.py` runs the complete pipeline once over all eight bundled images and returns the
     columns the paper's Tables I-III report: embedding rate, exactness at each stage, share
     statistics and masked-image fidelity, with the paper's published rate carried beside each row.
   - Averaged over the eight images this implementation measures 5.3250 bpp against the paper's
     5.2288 bpp. The closest image (`couple`, 0.0028 bpp apart) and the furthest (`boat`,
     0.6578 bpp apart) bracket a mean absolute gap of 0.2708 bpp, which is the expected cost of
     different substitute pictures and hand-placed MSAs rather than a different scheme.
   - 8 of 8 images recover byte for byte at Stages 1, 2 and 3, and the same 8 recover again with one
     share carrying tagged bytes damaged and routed around. Mean share entropy is 7.9993 bits, NPCR
     averages 99.6105 % against the 99.6094 % ideal of Eq. 20, and the masked images average
     38.24 dB PSNR at 0.9947 SSIM.
   - E21 writes this to `results/E21.csv` and `figures/E21_batch.png`, and
     `POST /api/analysis/batch` serves the same table to the dashboard's Batch tables step.

10. **The paper's comparison tables, with our own column filled in**
   - `pss/comparison.py` carries the ten average embedding rates the paper's Table III publishes and adds
     an eleventh: this implementation's measured mean, 5.3250 bpp. The competitor rates are quoted and
     never re-run - none of those schemes is reimplemented here.
   - Table IV's properties are restated the same way: the paper's claim about the other schemes on the
     left, and on the right what our code does, with the number that proves it. Share bytes really do span
     0 to 255, so no value has to be reserved for overflow and no location map exists; mean absolute
     adjacent correlation across the corpus is 0.0191; 8 of 8 images recover exactly at all three stages.
   - The dashboard shows both as a bar chart and a table under the corpus run, so the comparison is one
     screen rather than a claim in a slide.

11. **The paper's own worked examples, re-run**
   - `pss/worked_examples.py` feeds Figures 5 and 6 - the only places the paper prints real numbers - back
     through this project's code: `share_pairs` for the GF(2⁸) polynomials, `residual_sequence` for the
     prediction errors, the Huffman coder for the indicators, `expand_share` for the 2×4 expansion.
   - 13 of the 18 printed quantities come out unchanged. Two more differ only by convention: this project
     reads residuals block-major instead of the figure's row-major, which carries the same twelve symbols
     to the coder, and its own stream is 1,610 bits where the figure's toy code is 45 because the code
     table travels with it.
   - The three that do not match are the paper's own slips. Figure 5's four-share column repeats 236 in the
     top cell of shares 2 and 4, where the equations printed beside it give 202 and 19. Figure 6's decimal
     byte string `162 49 79 165 22 0` is its printed 45-bit indicator line with the third symbol written as
     `0011` rather than `00111` - pack the line exactly as printed and you get `162 56 167 210 139 0`, pack
     it at 44 bits and all six printed bytes come back.
   - The rest of Figure 6 reproduces cell for cell: the encrypted share, the share carrying the 3-byte code,
     the share carrying 11 bytes of additional data, all 14 slots that Eq. 15 grants a 4×4 share, and the
     masked block rebuilt from the low-resolution pair plus the residuals.
   - E22 writes every check to `results/E22.csv` and `GET /api/analysis/worked-examples` drives the
     dashboard's Worked examples step.

12. **The paper's neural networks, made safe for exact recovery**
   - **RCAN predictor** (`pss/rcan.py`, `models/rcan_x2_gray.pt`). The authors' weights are not public, so
     it was trained here at the size the paper's experiments use: 6 groups x 10 blocks, 64 channels, L1 loss,
     Adam from 1e-4 with a cosine schedule, 60,000 steps, BOSSbase 1.01 with an 8,000/2,000 split
     (`experiments/train_rcan.py`). Validation error on the guessed pixels fell from 5.244 (edge-directed) to
     4.140 grey levels, and the compressed residual was 7.2 % smaller on 20 of 20 photos. A first, smaller
     5 x 5 network (30,000 steps) reached 4.251; the larger one makes the code 1.0 % smaller.
   - **GICA inpainting** (`pss/gica.py`). The DeepFill v1 generator with contextual attention, loading the
     pretrained weights of `daa233/generative-inpainting-pytorch` (MIT, see `licenses/`). Only the owner runs
     it, so it cannot break exact recovery. E25 shows the trade-off the paper does not measure: GICA fills the
     box with natural texture instead of a smooth smear, but costs 0.35-0.46 % more code bits than the
     smooth fills, and was closer to the hidden pixels on only 2 of 8 images.
   - **Predictor ID and self-check.** The header (now 28 bytes, with the 64-bit tag) stores a 32-bit ID of the predictor (for RCAN,
     a hash of the weights file) and a keyed BLAKE2s check of the rebuilt image. A receiver with a different
     model, or whose guess differs from the owner's, stops with a clear error instead of returning a wrong
     image. E24, run with the first network, found that CPU and GPU guesses differ on 3 of 8 images; the self-check stopped all 3.
   - **Rounding guard** (`pss/guard.py`). A float network's output only flips between devices when a pixel
     sits next to a rounding edge. The owner stores the correct rounding for those few pixels at the end of
     the shared code stream, so the receiver rebuilds the same guess on any device. The guard bytes are
     counted when automatic mode compares predictors. The width is 2^-10 grey levels, three times the
     largest CPU/GPU difference measured (3.05e-4 over 100 photos), and, with the positions Golomb-Rice coded, costs 530-701 bytes per bundled image.
     With it, the GPU receiver was exact on all 8 bundled images (E26), 6 of which had a differing pixel
     without it, and on all 100 checked BOSSbase photos, 67 of which had one (E27).
   - **On the 2,000 BOSSbase test photos (E27)** RCAN was 8.29 % smaller than edge-directed and, guard
     included, 5.53 % smaller than the best integer predictor of each image, winning on 1,996 of 2,000.
   - **RCAN without PyTorch.** The trained network is also exported to ONNX (`models/rcan_x2_gray.onnx`,
     20 MB), so a normal laptop runs RCAN with ONNX Runtime (`pip install onnxruntime`, about 15 MB). The
     ONNX and PyTorch outputs differ by at most 7.6e-5, and 3 of 8 images had a differing pixel without
     the guard; with it, PyTorch-to-ONNX and ONNX-to-GPU were exact on all 8 (E28). In the two-machine
     test, shares were made on a laptop with ONNX Runtime and recovered on Kaggle's GPU with PyTorch:
     exact on all 8.
   - **Two-pass prediction (not in the paper)** (`pss/two_pass.py`). The receiver decodes every residual
     before it predicts, so the diagonal pixel of each 2x2 block can be rebuilt first and then used to guess
     the other two, which then have four true neighbours one pixel away. `two_pass` does this with a simple
     integer rule; `rcan2` uses RCAN for the diagonal and a second trained network
     (`models/rcan_pass2_gray.pt`, 1.27 M parameters, same data split, `experiments/train_pass2.py`)
     for the other two. One guard covers both passes and the share format is unchanged. On
     BOSSbase test photos (E29, E32), guard included, `rcan2` was 6.66 % smaller than RCAN and 11.83 % smaller
     than the best integer predictor of each image, smaller on every photo (per image 1.16-21.39 % below
     RCAN), and 13.84 % smaller than edge-directed. These figures use 1,980 photos: the 20 used to choose the
     network weights are left out. Its guard averaged 451 bytes. CPU owner and GPU receiver
     were exact on all 100 checked photos, 42 of which had a differing pixel without the guard. On the 8
     bundled images automatic mode picked `rcan2` on 7 and `two_pass` on sailboat, and recovery was exact
     on all 8, also with a GPU receiver.
   - **Embedding rate against the paper's 2,000-photo result (E32).** The paper's Fig. 12 prints a median of
     5.6007 bpp (quartiles 5.3112 and 5.9033) on its 2,000 BOSSbase test photos. With the code sizes measured
     here and a 60 x 40 protected box, RCAN gives a median of 5.5562 bpp (5.2673 and 5.8736) and `rcan2`
     5.6613 bpp (5.3857 and 5.9528). The RCAN trained here therefore lands close to the paper's, and the second
     pass moves slightly above it. The two sets are different random splits, the paper does not state the box
     size, and the code size is measured on the whole photo without a filled box, so this is a close
     comparison, not an exact one.
   - **Huffman tables by image area (not in the paper, E33)** (`pss/area_code.py`). The paper codes every
     prediction error with one Huffman table. Errors are small in smooth areas and large near edges, so here
     the diagonal errors are split into 4 areas and the side errors into 4 more, each with its own canonical
     table. The areas are computed from the preview and the already decoded diagonal errors, which the
     receiver also has, so no map is stored. The owner builds both formats and keeps the shorter one; the
     receiver recognises which was used, and older shares still open. On the 1,980 held-out photos, guard
     included, `rcan2` with this step was 11.22 % smaller than RCAN with one table and smaller on every photo
     (6.66 % came from the second network alone). Area tables were the shorter format on 1,606 photos; on the
     other 374 the extra tables cost more than they saved, so one table was kept. The median embedding rate is
     5.7409 bpp (quartiles 5.4922 and 5.9822), with the same limits on the comparison as E32. The code
     stream was decoded exactly on all 200 checked photos. `--coding single` gives the paper's format.
   - **Longer training of the second network.** It was first trained for 30,000 steps, then for 100,000 more
     with a falling learning rate. Validation error on the side pixels fell from 2.720 to 2.657 grey levels,
     and, with the first RCAN, the 2,000 test photos took 0.58 % fewer bits (smaller on 1,931), at no extra running cost. On the 8
     bundled images the gain was only 0.06 %, and sailboat became 1.5 % larger with `rcan2`.
   - **Self-ensemble, tried and not adopted (E31).** Averaging each network over 8 flips and rotations
     (with a one-pixel shift so the known pixels stay on their lattice) made `rcan2` only 0.31 % smaller on
     200 BOSSbase test photos (smaller on 181 of 200, measured with the first weights of both networks), while the network time per image rose from 291 ms to
     2,288 ms on the GPU. The gain does not justify eight times the work, so it is not a predictor option.
   - **LaMa inpainting (newer than the paper's GICA)** (`pss/lama.py`). The pretrained big-LaMa network
     (2021, Fourier convolutions, Apache-2.0) run through ONNX Runtime from the Carve/LaMa-ONNX export
     (`models/lama_fp32.onnx`, 208 MB, not stored in git). Only the owner runs it. On 200 BOSSbase test photos
     with one random 40-96 pixel box each (E30), its box error was 10.41 grey levels against 13.90 for Telea
     and 12.74 for GICA, PSNR 28.11 dB against 24.90 and 25.45, and LPIPS 0.123 against 0.387 and 0.221
     (lower looks more like the hidden pixels); it looked closer than Telea on 196 of 200 boxes and closer
     than GICA on 176. On the bundled images it cost about 0.4 % more code bits than Telea, and recovery
     stayed exact on all 8. It still leaves smudges on some faces (couple) and does not redraw a removed
     object (boat), which is the right behaviour for a privacy filler.
   - Training, GICA and the GPU tests need PyTorch, so they are run in a GPU notebook (Kaggle); with
     neither PyTorch nor ONNX Runtime the app and tests fall back to the integer predictors and OpenCV fills.

## System architecture

```mermaid
flowchart LR
    A[Owner uploads image] --> B[MSA selection]
    B --> C[Mask sensitive region]
    C --> D[Low-resolution image]
    D --> E[Predictor selection]
    E --> F[Residual + Huffman coding]
    F --> G[GF(2^8) threshold sharing]
    G --> H[Redundant-pixel expansion]
    H --> I[Four authenticated shares]
    I --> J[Data-hider payload]
    I --> K[Integrity verification]
    K --> L[Progressive recovery]
    L --> M[Stage 1: LR preview]
    L --> N[Stage 2: masked image]
    L --> O[Stage 3: exact original]
```

## Progressive recovery flow

```mermaid
sequenceDiagram
    participant Owner
    participant Shares
    participant Receiver
    participant Hider

    Owner->>Owner: Select MSA and predictor
    Owner->>Shares: Create four authenticated shares
    Hider->>Shares: Embed independent payload
    Receiver->>Shares: Verify available shares
    Receiver->>Shares: Select three valid shares
    Shares-->>Receiver: Stage 1 LR preview
    Shares-->>Receiver: Stage 2 masked image
    Shares-->>Receiver: Stage 3 exact original
    Receiver-->>Owner: Report exactness and used share indexes
```

## Repository layout

```text
pss/                 Core algorithm implementation
  msa.py             MSA preparation, restoration, adaptive selection
  inpainting.py      Telea, contextual multi-scale and GICA inpainting
  gica.py            GICA (DeepFill v1) generator for pretrained weights
  deep_models.py     RCAN-style fixed-point predictor metadata/backend
  predictor.py       Bilinear, edge-directed, MED, bicubic, RCAN-style and RCAN predictors, predictor IDs
  rcan.py            RCAN network used by the trained predictor
  guard.py           Rounding guard that keeps RCAN exact across devices
  pipeline.py        Owner encoding and progressive recovery
  sharing.py         GF(2⁸) pair sharing and reconstruction
  embed.py           Share expansion, headers, data hiding
  auth.py            Keyed share integrity verification
  capacity.py        Eq. 15 embedding-room envelope over the protected area
  runtime.py         Phase timings and the paper's complexity fit
  leakage.py         Measured coefficient candidates left by r-1 shares
  robustness.py      Damaged-share subset sweep and integrity-tag strength
  batch.py           One full pipeline pass per image, in the paper's table shape
  comparison.py      The paper's Table III/IV values, with our measured column filled in
  worked_examples.py The paper's Figures 5 and 6 re-run through the pipeline's own functions
api/                 FastAPI adapter used by the React dashboard
web/                 React/Vite/TypeScript research dashboard
experiments/         Reproducible E1–E22 experiment runner, plus RCAN training and E23–E33 scripts
models/              Trained RCAN weights (GICA weights are downloaded separately)
licenses/            Licence of the code the GICA network follows
tests/               Unit, integration, tamper, image, and extension tests
verify_flow.py       One command that checks the whole flow end to end
data/images/         Eight documented public sample substitutes
results/             CSV outputs and run metadata
figures/             Generated experiment figures
SPEC.md              Paper-inspired implementation specification
DEVIATIONS.md        Explicit differences from the paper
TESTING.md           Full automated, UI, and experiment testing guide
```

## Quick start

### Python environment

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -e ".[test]"
```

### Run the complete test suite

```bash
python -m pytest -q
```

### Run a CLI demonstration

```bash
python -m pss.cli demo \
  --image data/images/sailboat.png \
  --rect 300 300 60 40 \
  --seed 123 \
  --method auto \
  --out demo_out
```

The CLI prints the selected predictor and exact recovery checks. Expected output includes:

```text
Stage 2 exact: True
Stage 3 exact: True
```

For the whole flow in one command - all four 3-share combinations, a tampered share, a missing
share, an under-threshold set, a wrong key and a hidden text message - use:

```bash
python verify_flow.py data/images/sailboat.png
```

It prints one PASS/FAIL line per check and ends with `Result: 13/13 checks passed`. Point it at
your own photo with `--rect`, `--seed` and `--method` to show the scheme on an image from the room.

### Run the Streamlit fallback

```bash
streamlit run app.py
```

### Run the React research dashboard

Terminal 1, from the repository root:

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Terminal 2:

```bash
cd web
npm install
npm run dev
```

Open the URL printed by Vite, normally:

```text
http://127.0.0.1:5173
```

The dashboard flow is:

```text
Owner → Data hider → Receiver → Analysis → Batch tables → Worked examples → Summary
```

The Batch tables step runs the bundled corpus instead of the uploaded image, so the paper's per-image
rates can be shown beside the measured ones without any prior job. The Worked examples step does the
same for Figures 5 and 6: it re-runs the paper's own printed numbers and shows each value beside what
this implementation produces.

The Research Summary view is designed for a professor-facing demonstration. It explains the baseline, the project extensions, the current predictor decision, MSA coordinates, capacity, integrity state, and exact-recovery evidence.

## Running the experiments

Run the full reproducible experiment suite:

```bash
python experiments/run_all.py
```

The runner writes:

| Output | Purpose |
|---|---|
| `E1.csv` | Exact progressive recovery and share combinations |
| `E2.csv` | Practical embedding-rate comparison |
| `E3.csv` | Security metrics for generated shares |
| `E4_overview.png` | Visual pipeline overview |
| `E5.csv` | Wrong-key rejection and exact recovery |
| `E6.csv` | Runtime measurements per owner phase and receiver stage, mean ± std |
| `E6_scaling.csv` | Runtime across image sizes, for the complexity fit |
| `E6_runtime.png` | Phase cost and log-log growth against the paper's models |
| `E7.csv` | Capacity envelope: free room, MSA cost and residual cost at eleven protected areas |
| `E7_capacity.png` | The same curve against the Eq. 15 ceiling and the paper's 5 bpp claim |
| `E8.csv` | Predictor and residual-compression comparison |
| `E9.csv` | Measured threshold leakage: candidates left by r−1 shares and collapsed by the r-th |
| `E9_leakage.png` | Flat candidate-byte distribution and the 256→1 collapse |
| `E10.csv` | Data-hider capacity and round-trip test |
| `E11.csv` | Keyed tamper detection |
| `E12.csv` | Manual, hand-annotated and adaptive MSA placement with IoU and saliency-mass scores |
| `E12_adaptive_msa.png` | IoU of each automatic window against the annotation, plus the saliency map with every candidate box |
| `E13.csv` | One-tampered-share and one-missing-share recovery |
| `E14.csv` | Automatic predictor-selection evidence |
| `E15.csv` | All four three-share threshold combinations |
| `E16.csv` | Recovery and data-hider attack matrix |
| `E17.csv` | Final baseline-versus-extension evaluation |
| `E18.csv` | Telea/contextual and integer/RCAN-style fidelity comparison |
| `E19.csv` | Generalised (r, n) schemes: subsets verified, capacity shift, storage, encode time |
| `E19_thresholds.png` | Verified r-subset coverage per scheme and the capacity/storage trade-off |
| `E20.csv` | Every damaged-share subset: surviving valid shares, in/out-of-scope tampers, recovery outcome |
| `E20_tags.csv` | Per-share integrity-tag strength: blind-guess trials and accepts, replay rejection |
| `E20_robustness.png` | Where clean shares fall below the threshold, and the outcome of every subset |
| `E21.csv` | One full pipeline pass per bundled image, in the column shape of the paper's Tables I-III |
| `E21_batch.png` | Measured versus published rate per image, and share NPCR/UACI against their ideals |
| `E22.csv` | Every printed quantity of Figures 5 and 6, with what this implementation produces and why the two differ |
| `E22_worked_examples.png` | Figure 5's printed share column against its own equations, and the three byte packings of Figure 6's code |
| `final_report.md` | Generated presentation report |
| `final_manifest.json` | Seeds, backends, experiment coverage, and verification flags |
| `run_metadata.json` | Seeds, image provenance, methods, and experiment metadata |

The eight bundled images are documented in [`data/README.md`](data/README.md). They are public sample substitutes, not the exact images from the paper.

### Neural-network experiments (need PyTorch and a GPU)

These run outside `run_all.py`, in a GPU notebook such as Kaggle:

```bash
python experiments/train_rcan.py --data boss --groups 6 --blocks 10 --steps 60000 --cosine --resume   # train RCAN (about 5.5 h on Kaggle's free GPU)
python experiments/rcan_eval.py                         # E23 and E26
python experiments/gica_eval.py                         # E25, needs models/gica_gen.pt
python experiments/rcan_bossbase.py --data boss         # E27
pip install onnx onnxruntime
python experiments/export_onnx.py                       # writes models/rcan_x2_gray.onnx
python experiments/onnx_eval.py same                    # E28, PyTorch and ONNX on one machine
python experiments/onnx_eval.py make                    # on a laptop: shares made with ONNX Runtime
python experiments/onnx_eval.py check                   # on the GPU: recover those shares with PyTorch
python experiments/train_pass2.py --data boss           # train the second-pass network (about 41 min)
python experiments/train_pass2.py --data boss --resume models/rcan_pass2_gray.pt --cosine --seed 1 --steps 100000  # longer training (about 2.3 h)
python experiments/two_pass_eval.py boss --data boss    # E29 on the 2,000 test photos
python experiments/two_pass_eval.py bundled             # E29 on the eight bundled images
python experiments/heldout_summary.py                   # E32, held-out totals and embedding rate from the E29 file
python experiments/area_code_eval.py --data boss        # E33, area tables on 1,980 test photos (about 50 min)
python experiments/area_code_eval.py --summary          # E33 summary from the saved file, no GPU needed
pip install onnxruntime lpips
wget -O models/lama_fp32.onnx https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx
python experiments/lama_eval.py bundled                 # E30 on the eight bundled images
python experiments/lama_eval.py boss --data boss        # E30 on 200 BOSSbase test photos
python experiments/ensemble_eval.py --data boss         # E31, 8-way self-ensemble of rcan2
```

| Output | Purpose |
|---|---|
| `E23_rcan_compare.csv` | Automatic predictor selection with RCAN on the eight bundled images, guard cost included |
| `E24_rcan_determinism.csv` | CPU vs GPU RCAN guesses before the rounding guard, and what the self-check did |
| `E25_gica_compare.csv`, `E25_gica_fill.png` | Telea, contextual and GICA fills: error inside the box, code bits, exact recovery, side-by-side picture |
| `E26_rcan_guard.csv`, `E26_guard_sweep.csv` | CPU vs GPU receiver with the rounding guard, and guard size against guard width |
| `E27_rcan_bossbase_test.csv` | RCAN against the three integer predictors on the 2,000 BOSSbase test photos |
| `E28_onnx_same_machine.csv`, `E28_cross_machine.csv`, `E28_shares/` | PyTorch vs ONNX Runtime receivers, and laptop-made shares recovered on a GPU |
| `E29_two_pass_probe.csv` | First check of two-pass prediction with simple rules on the eight bundled images |
| `E29_two_pass_bossbase.csv`, `E29_two_pass_bundled.csv` | Two-pass prediction (`two_pass`, `rcan2`) against RCAN and the integer predictors, guard included, with the CPU vs GPU check |
| `E30_lama_bundled.csv`, `E30_lama_bossbase.csv`, `E30_lama_fill.png` | Telea, contextual, GICA and LaMa fills: box error, PSNR, LPIPS, code bits, exact recovery, side-by-side picture |
| `E31_self_ensemble.csv` | `rcan2` with and without 8-way flip averaging on each pass, guard included |
| `E32_heldout_summary.csv` | Embedding rate per predictor on 1,980 held-out BOSSbase photos, in the five-number shape of the paper's Fig. 12 |
| `E33_area_code_bossbase.csv` | Code size with one Huffman table and with area tables, for edge-directed, RCAN and `rcan2`, on the same 1,980 photos |

## How to discuss the results

The strongest claims supported by the implementation are:

- Exact Stage 1, Stage 2, and Stage 3 recovery is verified by array equality.
- Every r-subset of the default (3, 4) scheme is tested, and E19 repeats the sweep for (2, 3), (3, 5), (2, 5), (4, 5) and (5, 8).
- One invalid or unavailable share can be excluded while recovery remains exact.
- Two invalid or unavailable shares leave fewer than r valid shares and are rejected. E20 shows this is
  not an isolated case by damaging every subset of up to n-1 shares of every image.
- Tamper detection is reported against what the tag actually covers: every edit that reaches the
  extracted bytes was caught, and the edits that were not changed pixels the receiver never reads.
- Adaptive MSA placement is reproducible and remains inside the image.
- Automatic predictor selection is based on measured compressed residual length.
- E21 rebuilds the paper's per-image tables over the whole bundled corpus, so the agreement with the
  published rates is shown as eight rows with a stated gap rather than as one favourable number.
- The comparison with the other schemes stays inside what was measured here: our own average rate and our
  own share statistics beside the paper's quoted Table III values and Table IV properties. None of the
  competing schemes is reimplemented, and the tables say so.
- E22 runs the paper's own Figures 5 and 6 back through this code, so agreement is claimed one printed
  number at a time rather than as a description of the method - and the three values that do not agree are
  shown with the arithmetic inside the figure that explains them.
- The contextual inpainting and RCAN-style predictor backends are deterministic and preserve exact Stage 3 recovery.
- A trained RCAN predictor shrinks the residual stream, and exact recovery is protected by a predictor ID,
  a keyed self-check and a rounding guard; E24 shows the CPU/GPU risk is real, E26 shows the guard removes it.
- GICA gives a more natural Stage 2 image at a small, measured cost in code bits (E25).
- Data-hider payloads are independently extracted and CRC-validated.

Do not claim that the RCAN and GICA models are the authors' own weights, or that the measured security metrics prove cryptographic security. Present RCAN as retrained with the paper's settings, GICA as a public pretrained model, and interpret entropy, correlation, NPCR, and UACI as empirical measurements of generated shares.

## Limitations and honest scope

- The authors' RCAN and GICA weights are not public. RCAN was retrained here on BOSSbase with the
  paper's settings; GICA uses third-party pretrained weights trained on colour ImageNet patches and
  is fed grayscale images, which shows as blotchy texture on faces.
- GICA needs PyTorch; RCAN needs PyTorch or ONNX Runtime. The default path remains the deterministic integer/Telea baseline, which
  runs without it; `rcan_style` and `contextual` stay as lightweight architecture-inspired ablations.
- The eight images are public sample substitutes.
- The original paper's comparison schemes are quoted where noted; they are not reimplemented.
- The automatic MSA selector is a reproducible heuristic based on local texture, edges, or an
  Itti-Koch saliency map. It is scored against a hand annotation in E12 and does not claim to find
  what a human would choose to protect.
- The automatic predictor selector optimizes the compressed residual stream, not perceptual quality.
- The `(3,4)` code/MSA threshold recovery is a project extension and is documented separately from the paper-inspired baseline.

See [`DEVIATIONS.md`](DEVIATIONS.md) for the full decision record.

## Interface design direction

The primary dashboard uses a visual research-workspace language inspired by modern interactive
learning products: a floating rounded navigation bar, warm paper background, serif editorial
headings, restrained navy/cream controls, and a large visual work area for the image and MSA
selection. The styling is intentionally adapted to this project rather than copied from another
product; the research workflow and evidence remain the focus.

The visual hierarchy is designed for a live professor demonstration:

1. The hero explains the project in one sentence.
2. The Owner workspace makes the image and sensitive-region selection the focal interaction.
3. The workflow navigation keeps Data hider, Receiver, Analysis, Batch tables, Worked examples, and
   Summary one click away.
4. The Summary view presents quality metrics, the key-permission ladder, paper comparison, and
   attack evidence without requiring the evaluator to inspect source code.

## Documentation map

- [`SPEC.md`](SPEC.md) — paper-inspired algorithm and implementation specification.
- [`TESTING.md`](TESTING.md) — exact commands for unit tests, UI checks, API checks, and E1–E22 experiments.
- [`NEW_FEATURES_TESTING.md`](NEW_FEATURES_TESTING.md) — the ten features added on top of the paper, each with one command, its real output, and what to say about it.
- [`FINAL_REPORT.md`](FINAL_REPORT.md) — generated baseline-versus-extension summary for presentation.
- [`DEVIATIONS.md`](DEVIATIONS.md) — differences from the paper and project-extension decisions.
- [`data/README.md`](data/README.md) — image provenance and substitute-image mapping.

## Current verification status

The current implementation has been verified with:

```text
Python test suite: 138 passed; the RCAN and GICA tests are skipped without PyTorch and run in the GPU notebook
React/Vite production build: successful
Threshold-leakage enumeration: r-1 shares leave 256 uniform candidates, the r-th leaves exactly 1
Runtime sweep: decryption grows near-linearly with pixel count, within the paper's O(n log2 n) bound
Generalised thresholds: 288 of 288 tested r-subsets exact across six (r, n) schemes, capacity shift 0.000000 bpp
Capacity envelope: 88 encodes, all exact, peak 6.6198 bpp under the 7 bpp ceiling, 4.00 bits per protected pixel
Automatic MSA: saliency captures 1.8x more of each image's saliency than the hand annotation, agreeing with it on 0 of 8
Damaged-share sweep: 147 in-scope tampers detected and 0 missed, 77 out-of-scope edits all recovered byte-exact
Integrity tag: 64 bits, 0 accepts in 65536 blind guesses, replay rejected on all 32 shares
Batch paper tables: 8 of 8 images exact at all three stages, mean 5.3250 bpp against the paper's 5.2288 bpp
Scheme comparison: our measured 5.3250 bpp sits above every quoted Table III rate, whose strongest is 4.3072 bpp
Worked examples: 13 of the 18 printed quantities of Figures 5 and 6 reproduce unchanged, and the 3 that do not are shown to be the paper's own slips
Targeted E18 fidelity experiment: generated successfully
E18 optional-backend checks: Stage 3 exact and deterministic for all tested rows
Existing E1–E22 results and final report: retained and documented
```

The frontend build may print a non-blocking Vite bundle-size advisory; it does not prevent the dashboard from running.
