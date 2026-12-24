# Deviations and implementation decisions

This project follows `SPEC.md` and labels measured values separately from values quoted from the
paper. The following decisions are intentional:

1. The default irreducible polynomial is `0x11D`, because it reproduces the paper's worked example;
   `0x11B` remains available for parametrized GF tests.
2. Evaluation keys are sampled from `1..256-n`, avoiding zero and out-of-range points.
3. The default path uses OpenCV Telea inpainting and integer predictors. Optional fidelity modes
   add deterministic contextual multi-scale inpainting and an RCAN-style fixed-point predictor,
   which are architecture-inspired ablations. The paper's actual networks are added as optional
   PyTorch backends in item 21.
4. The Huffman matching-rule width includes zero with `ceil(log2(max_len + 1))`.
5. Canonical Huffman mode uses the high bit of the one-byte width marker as an internal format flag;
   the default paper-faithful format leaves that bit clear. It stores code lengths only; an earlier version
   also wrote the codes, which its reader did not expect. That mode was used only for the E8 size
   comparison, whose canonical columns were regenerated.
6. The supplied paper discrepancies D1-D7 are observations for the report, not silently corrected
   claims about the original publication.

7. The project extension adds `manual`, `auto_texture`, `auto_edge`, and `auto_saliency` MSA placement.
   Adaptive modes keep the requested rectangle dimensions and select the highest-scoring fixed-size
   window using local variance, Sobel gradient magnitude, or a deterministic Itti-Koch centre-surround
   saliency map; they are an experimental heuristic, not a claim about the paper's original MSA
   selector, which Section III-A cuts by hand. E12 scores each automatic window against a
   hand annotation in `data/reference_msa.json` and reports that saliency maximises its own proxy
   (1.8x more of the map's mass than the annotated box) while overlapping the human choice on none of
   the eight images. Salient is not the same as sensitive, so the dashboard shows the map and the
   owner confirms the box.
8. The project extension changes the compressed-code and MSA payload sharing from 4-of-4 to 3-of-4
   threshold sharing. This preserves the `(3, 4)` recovery contract and enables masked/original
   recovery after one missing or tampered share. The strict legacy recovery functions still require
   four supplied shares, while `recover_available` selects and reports a valid threshold subset.
9. E12 and E13 are project extension experiments for adaptive MSA and resilient recovery; their
   results must be reported separately from paper-quoted values.

10. The project extension adds automatic predictor selection. It evaluates bilinear,
    edge-directed, and MED on the masked image and chooses the candidate with the shortest
    paper-faithful compressed residual stream, using mean absolute residual as a deterministic
    tie-breaker. This is an adaptive project heuristic, not the RCAN model from the paper.
11. E14, E15, and E16 extend the evaluation: automatic predictor selection, all four threshold
    combinations, and a recovery/data-hider attack matrix. They should be reported as extension
    evidence rather than as measurements from the original publication.

12. The final evaluation adds PSNR, SSIM, MSE, and MAE as image-fidelity evidence. These metrics
    are reported for masked and exact-recovery outputs; exact recovery is represented as PSNR ∞,
    SSIM 1, MSE 0, and MAE 0.
13. E17 and `FINAL_REPORT.md` summarize baseline-versus-extension results. The report separates
    measured implementation results from quoted paper values and does not claim cryptographic
    security from empirical share metrics alone.

14. E18 compares the reliable baseline against the optional contextual and RCAN-style fidelity
    backends. The RCAN-style backend records a stable artifact hash and uses the five-group,
    five-block configuration described in the paper's architecture section; it is not trained
    RCAN and must be labelled accordingly.

15. The project generalises the threshold from the paper's fixed `(3, 4)` to any `(r, n)` with
    `2 <= r <= n`. Evaluation keys are drawn per share count so that `x_i = K + i` stays nonzero and
    pairwise distinct, which is the paper's own convention stated in its Section IV-C. The paper's
    experiments remain at `(3, 4)`; E19 measures the generalised schemes and shows that share
    geometry, pair count and free embedding room are unchanged, so `n` costs only storage and `r`
    costs only interpolation degree.
16. The hosted `/api/owner/encode` endpoint caps `n` at 32 shares because each job keeps every
    final share in memory. The library has no such cap and allows the field's full `n <= 255`.

17. The integrity tag is a keyed BLAKE2s digest truncated to **8 bytes** (`digest_size=8` in
    `pss/auth.py`), stored in the share header's reserved field. E20 measures what that buys:
    `65536` random tags (2048 per share, all 32 shares) were accepted `0` times, matching the
    tiny chance, and a tag replayed onto a tampered share was always rejected. The digest was first
    4 bytes, where a chosen-message collision needed only about 2^16 attempts; it was widened to 8
    bytes (about 2^32 attempts) at a cost of 4 header bytes per share. E20 also separates tampers by whether
    they reach the bytes the tag covers (header, LR preview and both streams): all
    `147` in-scope tampers were detected, and the `77` that slipped through edited pixels the
    receiver never reads, where Stage 3 stayed byte-exact.

18. E21 rebuilds the paper's per-image tables (Tables I-III) over the eight bundled substitutes and
    puts the measured rate beside `quoted_bpp`, the rate the paper published for the same image. Those
    quoted values now live in one place, `QUOTED_BPP` in `pss/batch.py`, which `experiments/run_all.py`,
    `/api/analysis/batch` and the tests all import, so a table cannot disagree with itself. The
    substitution is the honest limit of the comparison: the images are public samples, not the paper's,
    and the MSA rectangles are hand-annotated in `data/reference_msa.json`, so per-image gaps of a few
    tenths of a bpp are expected. Averaged over the corpus the measured rate came out within about
    0.1 bpp of the paper's 5.2288 bpp; the paper's numbers remain quoted values, not re-runs of the
    paper's own code.

19. The scheme comparison in `pss/comparison.py` is a **one-sided table**. Nine of its eleven embedding
    rates are the averages the paper prints in Table III; none of those schemes is implemented here, so
    they were not re-run and could not be if a reviewer asked. Only "This implementation" is measured,
    from the same E21 rows as the batch table, and the chart, the report and the API verdict each say so
    rather than letting a quoted bar look like a reproduced one. Table IV's seven properties are the
    paper's own prose from Section IV-F condensed to one line each, and the column next to them is what
    this corpus actually measured - so the property rows are the paper's claims and the last column is
    our evidence, never a restatement of the claim in different words.

20. `pss/worked_examples.py` re-runs Figures 5 and 6 through this project's own sharing, residual,
    Huffman and expansion code, and reports **three printed values that do not come out the same**. Two
    are in Figure 5's "Four shares" column, whose top cell repeats 236 for shares 2 and 4 where the
    equations printed beside the same figure give 202 and 19; `share_pairs` evaluates those equations and
    so disagrees with the column rather than with the arithmetic. The third is Figure 6's decimal byte
    string: the indicator line printed above it is 45 bits and packs to `162 56 167 210 139 0`, while the
    bytes the figure shows, `162 49 79 165 22 0`, are that same stream with the third symbol written as
    `0011` instead of `00111`. Nothing here is corrected, rounded or quietly re-derived - the mismatches
    are kept as rows in `results/E22.csv`, drawn in `figures/E22_worked_examples.png`, and shown in the
    dashboard with the arithmetic that explains each one, because a reproduction that reports only the
    values that agreed is not a reproduction. The ordering of the residual sequence is a deliberate
    difference too: the figure reads its 4×4 row-major and this project reads it block-major, which
    carries the same twelve symbols to the coder and so cannot change the compressed length, and that
    row is classified as a convention rather than as a disagreement.

21. The paper's two networks are included as optional PyTorch backends, with three safeguards the paper
    does not have.
    - **RCAN** (`pss/rcan.py`) is retrained here because the authors' weights are not public. It uses
      the paper's settings (BOSSbase 1.01, 8,000/2,000 split, 6 groups x 10 blocks, 64 channels, L1,
      Adam 1e-4). Three choices are this project's own: a nearest-neighbour skip so the network
      only learns the detail on top of the preview, 96 x 96 training patches, and 60,000 steps with a
      cosine schedule down to 1e-6. A first network used the 5 x 5 size from the paper's Section II.
      The known LR pixels are copied back into the output, as in the paper's Eq. 7.
    - **GICA** (`pss/gica.py`) is the DeepFill v1 generator with contextual attention, loading the
      pretrained weights of `daa233/generative-inpainting-pytorch` (MIT licence, kept in `licenses/`).
      Those weights were trained on colour ImageNet patches; grayscale input is copied to three channels,
      the hole is filled inside a 256 x 256 window around it, and only the hole is written back.
    - **Predictor ID and self-check.** The paper tells the receiver which predictor to use out of band and
      assumes its network gives the same output everywhere. Here the header grows from 16 to 24 bytes (28 with the later 64-bit tag) to
      store a 32-bit predictor ID (for RCAN, a hash of the weights file) and a keyed BLAKE2s check of the
      rebuilt Stage 2 image; both are covered by the share tag. E24 measured CPU and GPU RCAN guesses
      differing on 3 of 8 images, and the self-check stopped all 3 instead of returning a wrong image.
    - **Rounding guard** (`pss/guard.py`). The owner lists the RCAN pixels whose float output lies within
      a small width of a rounding edge and stores their correct rounding (positions Golomb-Rice coded) after the padded code bits in the
      shared code stream, so the header is unchanged and the guard is split and tagged like the code.
      Automatic selection counts the guard bytes. The width is 2^-10, three times the largest CPU/GPU
      difference measured on 100 BOSSbase photos (3.05e-4); narrower widths cost
      fewer bytes but 2^-16 already failed on 14 of those 100 photos. The guard only holds while the
      receiver's float output stays within that width of the owner's, so the self-check stays as the
      backstop. E26 and E27 report the results.
    - **ONNX Runtime.** RCAN is exported to ONNX so it runs without PyTorch. ONNX and PyTorch differ by at
      most 7.6e-5, inside the guard width; shares made on a laptop with ONNX Runtime were recovered
      exactly on a GPU with PyTorch (E28).
    - **Two-pass prediction (an addition, not a deviation).** The paper predicts all three missing pixels
      of a 2x2 block from the low-resolution image. Here the diagonal pixel is rebuilt first and a second
      trained network uses it to guess the other two; the receiver can do this because it decodes all
      residuals before predicting. One guard covers both passes. On 1,980 held-out BOSSbase photos it was
      6.66 % smaller than RCAN and smaller on all of them (E29, E32). The second network was trained for 30,000
      steps and then 100,000 more with a cosine learning-rate schedule.
    - **Huffman tables by area (an addition).** The paper uses one Huffman table for all errors. With
      `coding="areas"` the owner also tries 4 canonical tables for the diagonal errors and 4 for the side
      errors, chosen by local activity that the receiver can recompute, and keeps the shorter stream. An
      area stream starts with a zero byte, which the one-table format never uses, so the header is unchanged.
      `rcan2` with this step was 11.22 % smaller than RCAN with one table on 1,980 photos (E33). The library
      default stays `single`, the paper's format; the command line and website default to `areas`.
    - **LaMa fill (an addition).** The paper uses GICA (DeepFill v1). A newer pretrained network, LaMa, is
      offered as a further option through ONNX Runtime. On 200 BOSSbase photos it gave lower box error than
      GICA on 177 and a lower LPIPS on 176, for about 0.4 % more code bits than Telea (E30). GICA is kept so
      the paper's choice can still be reproduced.
    - These backends are optional: without PyTorch or ONNX Runtime the predictor and fill lists fall back to the integer
      predictors and OpenCV fills, and the RCAN/GICA tests are skipped.
