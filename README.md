# Progressive Secret Image Sharing (PSS-DRDHEI)

A reproducible, research-oriented implementation of **progressive secret image sharing with reversible data hiding in encrypted images**, inspired by the PSS-DRDHEI paper.

> **Important academic note:** this repository is a **simplified reproduction plus project extensions**. It does not claim to reproduce the paper's RCAN and GICA neural components exactly. The substitutions and extensions are documented in [`SPEC.md`](SPEC.md) and [`DEVIATIONS.md`](DEVIATIONS.md).

## At a glance

| Item | Current implementation |
|---|---|
| Threshold scheme | Any `(r, n)` with `2 ≤ r ≤ n ≤ 255` over GF(2⁸); `(3, 4)` is the default |
| Image format | 8-bit grayscale, normalized to 512 × 512 |
| Progressive outputs | LR preview, masked image, exact original |
| Sensitive region | Manual, texture-, edge- or saliency-adaptive MSA rectangle |
| Predictors | Bilinear, edge-directed, MED, RCAN-style fixed-point ablation, and automatic best-predictor selection |
| Inpainting backends | Telea baseline and deterministic contextual multi-scale fallback |
| Data hiding | Independent payload embedding with CRC validation |
| Integrity | Keyed BLAKE2s share tags and invalid-share rejection |
| Resilience extension | Masked/original recovery from any r valid shares |
| Interfaces | FastAPI + React/Vite dashboard and Streamlit fallback |
| Evaluation | E1–E22 CSV experiments and generated reports on eight bundled images |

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
   - The integrity tag is a 4-byte keyed BLAKE2s digest. E20 states what that buys and what it does
     not: 0 accepts in 65,536 blind guesses across all 32 shares, but a chosen-message collision
     needs only ~2^16 attempts, so production use should widen `digest_size` or move to HMAC.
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
  inpainting.py      Telea and contextual multi-scale inpainting
  deep_models.py     RCAN-style fixed-point predictor metadata/backend
  predictor.py       Bilinear, edge-directed, MED, bicubic, RCAN-style predictors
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
experiments/         Reproducible E1–E22 experiment runner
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
- Data-hider payloads are independently extracted and CRC-validated.

Do not claim that the project reproduces RCAN or GICA exactly, or that the measured security metrics prove cryptographic security. Present those components as documented simplifications and interpret entropy, correlation, NPCR, and UACI as empirical measurements of generated shares.

## Limitations and honest scope

- The original trained RCAN and GICA weights are not bundled. The default path remains the
  deterministic integer/Telea baseline; optional `rcan_style` and `contextual` modes are
  reproducible architecture-inspired ablations, not exact neural-network reproduction claims.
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
Python test suite: 124 passed
React/Vite production build: successful
Threshold-leakage enumeration: r-1 shares leave 256 uniform candidates, the r-th leaves exactly 1
Runtime sweep: decryption grows near-linearly with pixel count, within the paper's O(n log2 n) bound
Generalised thresholds: 288 of 288 tested r-subsets exact across six (r, n) schemes, capacity shift 0.000000 bpp
Capacity envelope: 88 encodes, all exact, peak 6.6198 bpp under the 7 bpp ceiling, 4.00 bits per protected pixel
Automatic MSA: saliency captures 1.8x more of each image's saliency than the hand annotation, agreeing with it on 0 of 8
Damaged-share sweep: 147 in-scope tampers detected and 0 missed, 77 out-of-scope edits all recovered byte-exact
Integrity tag: 32 bits, 0 accepts in 65536 blind guesses, replay rejected on all 32 shares
Batch paper tables: 8 of 8 images exact at all three stages, mean 5.3250 bpp against the paper's 5.2288 bpp
Scheme comparison: our measured 5.3250 bpp sits above every quoted Table III rate, whose strongest is 4.3072 bpp
Worked examples: 13 of the 18 printed quantities of Figures 5 and 6 reproduce unchanged, and the 3 that do not are shown to be the paper's own slips
Targeted E18 fidelity experiment: generated successfully
E18 optional-backend checks: Stage 3 exact and deterministic for all tested rows
Existing E1–E22 results and final report: retained and documented
```

The frontend build may print a non-blocking Vite bundle-size advisory; it does not prevent the dashboard from running.
