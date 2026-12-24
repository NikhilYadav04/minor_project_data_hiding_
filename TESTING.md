# Testing guide

This guide tests the completed **reproduction and project extensions**. The optional contextual and
RCAN-style backends are tested as deterministic architecture-inspired ablations. The paper's RCAN
(retrained here) and GICA (public pretrained weights) need PyTorch; their tests are skipped without it
and are covered in section 22.

## Current verified status

The latest local verification is:

```text
Python test suite: 138 passed, RCAN and GICA tests skipped without PyTorch
React/Vite production build: successful
Experiment outputs: existing E1–E18, with E6 extended by the size sweep, E9 replaced by a
measured candidate enumeration, E19 added as the generalised (r, n) threshold sweep, E20 as
the damaged-share robustness sweep, E21 as the batch pass over all eight images and E22 as
the paper's own Figures 5 and 6 re-run value by value
```

## 1. Install the project

From the repository root:

```bash
python -m pip install -e ".[test]"
```

Check the runtime:

```bash
python --version
python -c "import numpy, cv2, pytest; print(numpy.__version__, cv2.__version__, pytest.__version__)"
```

## 2. Run the automated tests

Run the complete suite:

```bash
python -m pytest -q
```

The suite covers:

- GF(2^8) arithmetic and the paper's Fig. 5 vectors.
- All four 3-of-4 share combinations, and every r-subset of the (2, 3), (3, 5), (2, 5), (4, 5)
  and (5, 8) schemes, including the share-geometry and capacity invariance of n.
- Predictor properties and residual reconstruction.
- Bilinear, edge-directed, MED, bicubic, and automatic predictor comparisons.
- Huffman round trips, including constant and all-symbol inputs, in both table formats.
- Area-table round trips, and that the shorter format is kept and recovers from three shares.
- Expansion, core payload extraction, data-hider CRC validation.
- Stage 1, Stage 2, and Stage 3 recovery.
- MSA and no-MSA cases.
- Wrong-key, insufficient-share, and capacity-error behavior.
- Keyed integrity verification and tampered-share detection.
- Presence, dimensions, and dtype of the eight bundled test images.
- Owner-to-receiver backend smoke behavior used by the UI.
- Adaptive MSA selection, automatic predictor selection, resilient recovery, and extension APIs.
- Recovery from any explicitly chosen subset of r shares, including a withheld share, and the
  rejection of indexes outside the scheme.
- The `/api/owner/encode` `(r, n)` form fields, the `threshold` object in every job response, and
  the host-side share-count limit.
- Threshold leakage: two shares leave 256 equally plausible secret bytes per pixel pair and the
  third share collapses them to exactly one.
- Runtime phases, the 128→512 px size sweep, and the fitted complexity exponents.
- The Eq. 15 capacity envelope, including the measured bits-per-protected-pixel cost and the refusal
  boundary.
- Itti-Koch saliency window selection, its IoU and saliency-mass scoring against the hand annotation,
  and the annotation's coverage of all eight images.
- The damaged-share sweep: in-scope tamper detection, out-of-scope byte-exactness, and the 8-byte
  tag width, blind-guess and replay measurements.
- The batch engine: paper table columns per image, the summary means, the paper's quoted eight rates
  and their published average, and the fallback window for an unannotated image.
- The comparison tables: the paper's ten quoted Table III rates, and the rule that only our own row and
  our own column are measured, with every Table IV cell derived from the batch summary.
- The worked examples: Figure 5's shares straight out of `share_pairs`, Figure 6's residual sequence and
  three 4×4 share grids reproduced cell for cell by `expand_share`, the Eq. 15 slot count for a 4×4
  share, and the exact byte strings that show where the paper's own printed values disagree with it.

## 3. Run a deterministic CLI demonstration

Create a temporary 512x512 image:

```bash
python -c "import cv2,numpy as np; y,x=np.indices((512,512)); cv2.imwrite('demo_input.png',((7*x+13*y+x*y%31)%256).astype('uint8'))"
```

Run the complete owner and receiver flow:

```bash
python -m pss.cli demo \
  --image demo_input.png \
  --rect 300 300 60 40 \
  --seed 123 \
  --method edge_directed \
  --out demo_out
```

Expected output includes:

```text
Stage 2 exact: True
Stage 3 exact: True
```

The output directory should contain the original, masked, LR, expanded-share, final-share, and
recovered images. Remove the temporary files afterward if desired:

```bash
rm -rf demo_input.png demo_out
```

On Windows PowerShell, use `Remove-Item -Recurse -Force demo_out`.

For a single command that checks the whole flow rather than one run, use `verify_flow.py`. It
creates the shares, recovers all three stages from each of the four 3-share combinations, tampers
with one share, removes one, refuses an under-threshold set and a wrong key, hides and extracts a
text message, and prints a PASS/FAIL line per check plus the images it produced:

```bash
python verify_flow.py data/images/sailboat.png
```

Expected output ends with:

```text
Result: 13/13 checks passed. Images saved in <project>/verify_out
```

Point it at your own photo with `python verify_flow.py path/to/photo.jpg --rect 200 200 80 60
--seed 7`, and add `--method` to force a predictor instead of the default `auto`.

## 4. Verify the eight bundled images

The project includes these local files:

```text
data/images/airplane.png
data/images/baboon.png
data/images/boat.png
data/images/couple.png
data/images/elaine.png
data/images/man.png
data/images/peppers.png
data/images/sailboat.png
```

They are 512x512 grayscale public sample substitutes, not the exact paper images. Their source
mapping is documented in `data/README.md`.

Verify them with:

```bash
python -m pytest tests/test_data_images.py -q
```

Expected result:

```text
1 passed
```

## 5. Run the experiment suite

```bash
python experiments/run_all.py
```

Expected files:

```text
results/E1.csv
results/E2.csv
results/E3.csv
results/E5.csv
results/E6.csv
results/E6_scaling.csv
results/E7.csv
results/E8.csv
results/E9.csv
results/E10.csv
results/E11.csv
results/E12.csv
results/E13.csv
results/E14.csv
results/E15.csv
results/E16.csv
results/E17.csv
results/E18.csv
results/E19.csv
results/E20.csv
results/E20_tags.csv
results/E21.csv
results/E22.csv
results/final_report.md
results/final_manifest.json
results/run_metadata.json
figures/E2_bpp.png
figures/E4_overview.png
figures/E6_runtime.png
figures/E7_capacity.png
figures/E8_residuals.png
figures/E8_embedding_rate.png
figures/E9_leakage.png
figures/E12_adaptive_msa.png
figures/E19_thresholds.png
figures/E20_robustness.png
figures/E21_batch.png
figures/E22_worked_examples.png
```

`E8.csv` contains the predictor comparison, including MED.

`E11.csv` contains the tampered-share detection results. E12-E22 contain the project-extension
experiments described in Sections 12 and 14. `E18.csv` contains the targeted paper-fidelity
comparison between Telea/contextual inpainting and integer/RCAN-style prediction. `E19.csv` contains
the generalised (r, n) sweep: subsets verified, the bpp shift against (3, 4), share storage and
encode time per scheme. `E7.csv` contains the capacity envelope: one row per image and protected
area, with the MSA stream cost, the residual stream cost, the free room left and whether Stage 3
still recovered exactly. `E20.csv` contains the damaged-share sweep: one row per damaged subset of
every image, with the shares that still pass the tag check, whether recovery was attempted, whether
Stage 3 stayed byte-exact, and the tampers split by whether they reach the bytes the tag covers.
`E20_tags.csv` records the measured strength of the 8-byte digest per share.
`E21.csv` contains one complete pipeline pass per bundled image in the column shape of the paper's
Tables I-III, with the paper's published rate for the same image carried in `quoted_bpp`.
`E22.csv` contains one row per printed quantity in Figures 5 and 6 - what the paper shows, what this
implementation produces, and whether the two differ by an exact match, a documented convention or a
slip in the figure itself. It should hold 18 rows sorted 13 exact, 3 paper slips and 2 conventions.

Check the correctness and data-hider results:

```bash
python -c "import pandas as pd; e1=pd.read_csv('results/E1.csv'); e7=pd.read_csv('results/E7.csv'); e10=pd.read_csv('results/E10.csv'); e11=pd.read_csv('results/E11.csv'); print('E1:', e1[['stage1_pass','stage2_pass','stage3_pass']].all().all()); print('E7:', bool(e7['exact'].all()), float(e7['bpp_paper'].max()) <= 7.0); print('E10:', e10['round_trip'].all()); print('E11:', e11['tampered_share_rejected'].all())"
```

All four values should be `True`. E7 prints two: every protected area recovered exactly, and no
configuration exceeded the 7 bpp ceiling of Eq. 15.

Check the robustness sweep:

```bash
python -c "import pandas as pd; e20=pd.read_csv('results/E20.csv'); tags=pd.read_csv('results/E20_tags.csv'); print('missed in-scope tampers:', int(e20['in_scope_missed'].sum())); print('clean shares wrongly rejected:', int(e20['clean_rejected'].sum())); print('exact recoveries:', int((e20['stage3_exact']==True).sum()), 'of', int(e20['stage3_exact'].notna().sum())); print('tag bits:', tags['tag_bits'].unique(), '| blind accepts:', int(tags['guess_accepts'].sum()), 'of', int(tags['guess_trials'].sum()), '| replay rejected:', bool(tags['replayed_tag_rejected'].all()))"
```

The first two should be `0`, every attempted recovery should be exact, and no blind tag guess should
be accepted. Out-of-scope tampers are expected to be non-zero and are not failures: those edits leave
untouched the bytes the tag covers, so the recovered image stays byte-exact anyway.

Check the batch paper tables:

```bash
python -c "import pandas as pd; e21=pd.read_csv('results/E21.csv'); print('images:', len(e21)); print('exact:', bool(e21[['stage1_exact','stage2_exact','stage3_exact']].all().all())); print('resilient:', bool(e21['tampered_recovery_exact'].all())); print('mean bpp:', round(float(e21['bpp_paper'].mean()),4), 'against paper:', round(float(e21['quoted_bpp'].mean()),4)); print('mean absolute gap:', round(float(e21['bpp_delta'].abs().mean()),4)); print('mean NPCR:', round(float(e21['npcr'].mean()),4))"
```

`images` should be 8, both boolean checks `True`, and the NPCR mean should sit within about 0.01
points of the 99.6094 ideal. The mean measured rate is not expected to equal the paper's mean: the
substitute images and hand-placed MSAs differ, so read `bpp_delta` per image rather than treating the
average as a pass or fail.

Confirm the image source and dimensions in:

```text
results/run_metadata.json
```

The expected source value for the bundled files is:

```json
"bundled_public_substitute"
```

## 6. Test MED and predictor selection

Run the predictor-specific tests:

```bash
python -m pytest tests/test_predictor.py -q
```

Run a MED CLI demonstration:

```bash
python -m pss.cli demo \
  --image data/images/sailboat.png \
  --rect 300 300 60 40 \
  --seed 123 \
  --method med \
  --out med_demo_out
```

Expected output:

```text
Stage 2 exact: True
Stage 3 exact: True
```

The MED predictor is a deterministic integer predictor. It is an original lightweight extension for
this project and is not claimed to be the RCAN network used in the paper.

## 7. Test tampered-share detection

Run the tamper tests:

```bash
python -m pytest tests/test_tamper.py -q
```

The tests verify that:

- Four untouched shares are valid.
- Modifying one share causes integrity verification to fail.
- The modified share is excluded by `find_valid_shares`.
- Recovery does not silently accept the corrupted four-share set.
- Data-hider embedding in the free area does not invalidate the share tag.

The experiment result is stored in:

```text
results/E11.csv
```

Each row should report:

```text
clean_valid_count = 4
tampered_valid_count = 3
tampered_share_rejected = True
```

## 8. Test the Streamlit UI

Start the app:

```bash
streamlit run app.py
```

In the browser:

1. Upload a grayscale PNG or JPEG.
2. Leave the default predictor as `edge_directed`.
3. Set an MSA rectangle, for example top `300`, left `300`, height `60`, width `40`.
4. Click **Create shares**.
5. Confirm that the masked image, four final shares, and embedding rates appear.
6. In **Data hider**, choose a share, enter text such as `test payload`, and click **Embed payload**.
7. Click **Extract payload** and confirm the same text is returned.
8. In **Receiver**, select three shares and confirm an LR image appears.
9. Select all four shares and confirm the masked and original images appear.
10. In **Metrics**, confirm entropy, correlation, NPCR, and UACI rows are displayed.
11. Repeat share creation with predictor `med` and confirm Stage 2 and Stage 3 remain exact.
12. Modify a generated share file or use the tamper test and confirm the receiver reports the share
    as tampered rather than treating it as valid.

The backend UI smoke test is included in `tests/test_app_smoke.py`; the manual steps above verify the
interactive browser behavior.

## 9. Test the React research dashboard

Start the FastAPI backend from the repository root:

```bash
python -m uvicorn api.main:app --reload --port 8000
```

In a second terminal, start the frontend:

```bash
cd web
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

Verify this flow:

1. Open **Owner**.
2. Upload one of the eight files in `data/images/`.
3. Drag across the image to create the amber MSA rectangle.
4. Confirm the rectangle dimensions update while dragging.
5. Choose `Bilinear`, `Edge directed`, `MED`, `RCAN-style fixed-point`, and `Automatic best predictor` in separate runs.
6. Try Manual, Automatic · texture, Automatic · edges and Automatic · saliency MSA modes. The three
   automatic modes redraw the rectangle for you and saliency also shows the heat map it scored, so
   you can see why it landed where it did. Confirm the selected coordinates are displayed after
   **Create protected shares**.
7. Try both inpainting backends: **Telea baseline** and **Contextual multi-scale**. The latter
   should be described as a deterministic GICA-inspired fallback, not exact GICA.
8. Confirm the masked image and the configured number of shares appear after **Create protected
   shares**, and that the header, the nav chip and the Receiver page all report the same (r, n).
9. Set the scheme to 2 shares with threshold 2, encode, and confirm the share grid becomes two cards
   and the Receiver now demands exactly two. Raise n above r again and confirm the threshold input
   follows the share count.
10. Open **Data hider**, add a short text payload, and extract it again.
11. Open **Receiver**, pick which r of the n share chips are supplied, and run Stage 1, Stage 2, and
    Stage 3. Recovery uses exactly the subset you select and reports which shares were used and which
    stayed withheld. **Run automatic recovery** ignores the selection, verifies every share, and uses
    the first valid subset of r shares.
12. Confirm each result reports an exact match and shows the used valid-share indexes.
13. Open **Analysis**, confirm the entropy chart and share metrics table appear, then choose the r−1
    shares an attacker holds under **Threshold leakage** and click **Enumerate candidates**. The
    histogram should stay flat across all 256 byte values, secret entropy should read 8.000 bits,
    and the candidate count once one more share appears should be exactly 1.
14. In **Runtime and complexity**, click **Measure runtime**. The phase bars should show owner
    encoding split into inpaint, predict, compress, share and embed, plus the three receiver
    stages. The size sweep should report a fitted decryption exponent close to 1 and compare it
    with the paper's O(n log₂ n) bound over the same pixel span.
15. In **Capacity against the Eq. 15 ceiling**, click **Measure envelope**. Eleven encodes of your
    own image run in a few seconds; the stacked bands (MSA stream, residual stream, free room) should
    stay under the 7 bpp line, the vertical marker should sit at the protected area you drew, and the
    exact-recovery count should equal the number of points swept.
16. In **Robustness beyond one bad share**, click **Run sweep**. Every subset of up to n−1 shares of
    your own job is damaged and re-recovered; the bars should split into exact recoveries, threshold
    refusals and tampers that never reached the tagged bytes, the counts of exact plus refused should
    equal the subsets at each damage level, and the verdict should name the 64-bit tag.
17. Open **Batch tables** and click **Run all eight images**. It takes about fifteen seconds and needs
    no uploaded job: the table should list all eight bundled images with a measured and a published
    rate side by side, every exactness cell should read `yes`, including the damaged-share rows, and
    the NPCR bar should sit on the ideal line. The verdict should quote the mean measured rate against
    the paper's mean and name the widest per-image gap.
18. Open **Worked examples**. It loads on its own and needs no job: the six counts should read 18
    checked, 13 reproduced, 2 conventions, 3 disagreements, the field polynomial `0x11d` and 14 of 14
    Figure 6 slots. In the stacked share column exactly two cells should be highlighted - the repeated
    236 - and the byte-packing table should show the printed 45-bit line failing to reproduce the
    printed bytes while the 44-bit line reproduces all six.
19. Open **Research Summary** and confirm the baseline, extensions, predictor decision, MSA
    coordinates, integrity state, and conclusion are shown.

The backend integration test can be run without starting the server manually:

```bash
python -m pytest tests/test_api.py -q
```

## 10. Boundary and failure checks

The following should fail clearly rather than silently succeeding:

- The strict legacy Stage 2 endpoint with only two or three shares. The research-extension
  `/api/receiver/recover-auto` endpoint intentionally accepts any valid subset of r shares.
- Recovery with a wrong master seed.
- Data-hider extraction with a wrong hiding key.
- An MSA whose payload exceeds the redundant capacity.
- An image with odd height or a width not divisible by four.
- A modified share with an invalid integrity tag.
- A `(r, n)` request with `r` above `n`, `r` below 2, or more shares than the hosted limit allows.

The automated suite covers these cases. To inspect a specific test:

```bash
python -m pytest tests/test_negative.py -q
```

## 11. Test interpretation

The strongest correctness checks are exact array comparisons, not visual similarity:

```python
np.array_equal(stage2, owner_output.masked)
np.array_equal(stage3, original)
```

For exact recovery, PSNR should be reported as `∞ (exact)`. Security metrics such as entropy,
correlation, NPCR, and UACI are measurements of the generated shares and should not be presented as
proof of the security of the original paper's neural-network implementation.


## 12. Test the research extensions

Run the extension tests:

```bash
python -m pytest tests/test_research_extensions.py -q
```

They verify that adaptive texture and edge selectors are reproducible, the selected MSA remains
inside the image, and masked/original recovery succeeds with one tampered or missing share. Two
tampered shares are rejected because fewer than three valid shares remain.

Run the API extension test:

```bash
python -m pytest tests/test_api.py -q
```

The API test verifies `msa_mode=auto_texture`, `auto_edge` and `auto_saliency` previews against the
placement the encoder actually used, and `/api/receiver/recover-auto`.

After running the experiment suite, inspect:

```text
results/E12.csv
results/E13.csv
```

E12 places the same 60×40 window by hand annotation, from the image centre, and by texture, edge and
saliency scores, then reports each placement's IoU against the annotation and the share of the
saliency map it captures; `figures/E12_adaptive_msa.png` shows both the IoU bars and the saliency map
with all four candidate boxes. E13 reports automatic recovery
from one tampered share and one missing share for Stages 1, 2, and 3.


## 13. Test automatic predictor selection

Run:

```bash
python -m pytest tests/test_research_extensions.py -q
python -m pytest tests/test_api.py -q
```

Choose `Automatic best predictor` in the React Owner workflow. The run should report the selected
predictor and a comparison table containing bilinear, edge-directed, and MED compressed bit
lengths. The selected method is the candidate with the shortest compressed residual stream, and
Stage 3 must remain exact.

## 14. Test the complete research experiment matrix

Run the experiment module directly if the full suite is already familiar:

```bash
python -c "import experiments.run_all as r; images=r.load_images(); r.e14_auto_predictor(images); r.e15_threshold_matrix(images); r.e16_attack_matrix(images); r.e19_threshold_generalisation(images); r.e20_robustness_sweep(images); r.e21_batch_evaluation(images)"
```

Inspect:

```text
results/E14.csv
results/E15.csv
results/E16.csv
results/E19.csv
figures/E19_thresholds.png
results/E20.csv
results/E20_tags.csv
figures/E20_robustness.png
results/E21.csv
results/E22.csv
figures/E21_batch.png
figures/E22_worked_examples.png
```

E14 records the automatic predictor decision and exact recovery. E15 tests all four combinations of
three available shares for Stages 1, 2, and 3. E16 covers one-pixel tampering, block tampering, one
missing share, two missing shares, wrong master key, wrong data-hider key, and a corrupted data-hider
payload. E17 compares the baseline and final configurations using compression, embedding-rate,
PSNR/SSIM/MAE, exact recovery, and one-tampered-share recovery. The expected interpretation is recovery with one invalid/unavailable share and rejection
when fewer than r valid shares remain.
E19 re-encodes every image as (3, 4), (2, 3), (3, 5), (2, 5), (4, 5) and (5, 8), verifies exact
Stage 3 recovery from the tested r-subsets, confirms that r−1 shares are rejected, and records the
bpp shift against (3, 4). Every subset should be exact, `below_threshold_rejected` should be true,
and `bpp_free_abs_delta` should be 0 for every scheme except the reference.
E20 goes past E13's single bad share: for each image it damages every subset of up to n−1 shares and
records how many shares still pass the tag check. With the default (3, 4) pair the cliff is two
damaged shares, because only two then survive verification and r is 3. Read `in_scope_missed`, which
should stay 0, separately from `out_of_scope_tampers`, where recovery is expected to succeed.
E21 runs the whole pipeline once per bundled image and reports it in the shape of the paper's
Tables I-III, beside `quoted_bpp`, the rate the paper published for that same image. Every row should
be exact at all three stages and exact again after one share is damaged; the rates will not match the
paper one for one, and `bpp_delta` is where that difference is stated rather than hidden.
E22 is the same idea applied to the two figures that carry numbers instead of averages. It asks this
implementation to reproduce 18 printed quantities one at a time and records which of them are
reproduced, which differ only by an ordering or coding convention, and which are values the figure
disagrees with itself.

## 15. Use the Research Summary view

Open the seventh dashboard step after creating shares. It summarizes the baseline reproduction, the
project extensions, the selected predictor, MSA coordinates, embedding room, integrity state,
and the exact-recovery conclusion for the current live run.

The fifth and sixth steps are the two that do not read the live job. **Batch tables** runs the bundled
corpus through `pss/batch.py` and shows the measured rate of each image beside the rate the paper
published for it; **Worked examples** feeds Figures 5 and 6 back through `pss/worked_examples.py` and
shows each printed value beside what this code produces. Use them when the question is "does your
implementation agree with the paper?" rather than "does this image recover?".

## 16. Test the batch paper tables

Run the batch experiment on its own:

```bash
python -c "import experiments.run_all as r; images=r.load_images(); r.e21_batch_evaluation(images)"
```

It takes roughly fifteen seconds for eight encodes, thirty-two recoveries and the statistics of every
share produced. Inspect `results/E21.csv` and `figures/E21_batch.png`, then check the endpoint:

```bash
python -c "import json; from fastapi.testclient import TestClient; from api.main import app; print(json.dumps(TestClient(app).post('/api/analysis/batch', json={'predictor': 'med'}).json()['summary'], indent=2))"
```

`images` should be 8, `stage3Exact`, `allExact`, `resilientRecoveries` and
`tamperedSharesDetected` should all read 8, and `meanBppPaper` should sit within about 0.1 bpp of
`meanQuotedBpp`. The two paths use the same engine, so the endpoint and the CSV must agree exactly.

The same response carries the comparison tables. Check them without a second run:

```bash
python -c "import pandas as pd; from pss.comparison import comparison; from pss.batch import QUOTED_BPP; rows=pd.read_csv('results/E21.csv').to_dict('records'); c=comparison(rows); print('rows:', len(c['rates']), '| measured:', sum(r['ours'] for r in c['rates'])); print('ours bpp:', c['measuredAverageBpp'] if 'measuredAverageBpp' in c else c['measured_average_bpp']); print('paper:', c['paper_average_bpp'], '| best competitor:', c['best_competitor_bpp']); print('cells:', sum(1 for f in c['features'] if f['measured']), 'of', len(c['features']))"
```

`rows` should be 11 - the paper's ten plus ours - exactly one of them flagged `ours`, the paper average
should be 5.2288, the strongest competitor 4.3072, and every Table IV property should carry a measured
cell. If our measured average ever falls below 4.3072 bpp, the verdict sentence changes but the table
stays honest: it never hides the competitor rates.

## 17. Test the paper's worked examples

Re-run Figures 5 and 6 through the functions the pipeline actually uses:

```bash
python -c "from pss.worked_examples import worked_examples as w; s=w()['summary']; print(s['checks'], s['exact'], s['paper_slips'], s['conventions'], s['field_polynomial'])"
```

That should print `18 13 3 2 0x11d`. The three disagreements are the paper's own arithmetic, not this
implementation's, and each one is expected to stay a disagreement:

```bash
python -c "from pss.worked_examples import worked_examples as w; [print(c['kind'], '|', c['quantity'], '|', c['paper_prints'], '->', c['this_implementation']) for c in w()['checks'] if c['kind'] == 'paper slip']"
```

Two rows should name Figure 5's four-share column, shares 2 and 4, where the figure repeats 236 and its
own equations give 202 and 19. The third should be Figure 6's decimal byte string: packing the printed
45-bit indicator line gives `162 56 167 210 139 0`, while packing it as 44 bits - the third indicator
written `0011` instead of `00111` - gives the printed `162 49 79 165 22 0` exactly. `figure6_variant_matches`
should be `True`, which is what shows the stray bit is the whole error.

Everything else in Figure 6 is reproduced cell for cell, so these should all read `True`:

```bash
python -c "from pss.worked_examples import worked_examples as w; f=w()['figure6']; print(f['sequence_matches'], f['encrypted_match'], f['final_match'], f['embedded_match'], f['masked_rebuilt_exact'], f['used_slots'], '/', f['capacity_slots'])"
```

Then write the experiment files and check the endpoint serves the same values:

```bash
python -c "import experiments.run_all as r; r.e22_worked_examples()"
python -c "import json; from fastapi.testclient import TestClient; from api.main import app; print(json.dumps(TestClient(app).get('/api/analysis/worked-examples').json()['summary'], indent=2))"
```

`results/E22.csv` should hold 18 rows and `figures/E22_worked_examples.png` should show the two share
columns and the three byte packings. The endpoint's `paperSlips` count, and every grid in
`figure6`, must agree with the CSV - the dashboard and the experiment read one engine.

## 18. Test final evaluation and generated report

Run the final comparison and report generation directly:

```bash
python -c "import experiments.run_all as r; images=r.load_images(); r.e17_final_evaluation(images); r.write_final_report(images)"
```

This writes `results/E17.csv`, `results/E18.csv`, `results/final_report.md`,
`results/final_manifest.json`, and the root-level `FINAL_REPORT.md`. E17 contains 40 rows for
8 images × 5 configurations. E18 contains 32 targeted rows for 8 images × 4 fidelity
configurations. The E17 and E18 exact-recovery checks should pass for all rows.

For the targeted fidelity comparison without waiting for the full suite, run:

```bash
python -c "import experiments.run_all as r; images=r.load_images(); r.e18_paper_fidelity(images)"
```

## 19. Documentation consistency check

Before a presentation, confirm these files agree with the implementation:

- `README.md` describes the current React/FastAPI dashboard and E1–E22 outputs.
- `SPEC.md` distinguishes the paper-inspired baseline from project extensions.
- `DEVIATIONS.md` records the Telea/integer baseline, contextual/RCAN-style fidelity track,
  adaptive MSA, automatic predictor selection, three-share resilient code/MSA recovery, and the three
  printed values of Figures 5 and 6 that this implementation disagrees with.
- `data/README.md` identifies the bundled images as public substitutes.
- `FINAL_REPORT.md` summarizes the final baseline-versus-extension evidence.
- `NEW_FEATURES_TESTING.md` lists the ten features added on top of the paper, and every command in it
  must still print the output it quotes.

The README is the professor-facing entry point; `TESTING.md` is the reproducibility procedure;
`SPEC.md` and `DEVIATIONS.md` provide the technical and academic context.


## 20. Verify the visual redesign

Start the FastAPI and Vite services, then open the dashboard at the URL printed by Vite. Confirm:

- A floating rounded navigation bar replaces the old fixed sidebar presentation.
- The warm paper background and large serif hero heading render without clipping.
- Owner, Data hider, Receiver, Analysis, Batch tables, Worked examples, and Summary remain reachable
  from the navigation, numbered 01 to 07.
- The Owner workspace still exposes the image selector, adaptive MSA modes, predictor selection,
  and share creation controls.
- The redesign remains usable at narrow widths, where the navigation wraps into a horizontal
  scrollable workflow row.

The redesign changes presentation only; the existing Python, API, and exact-recovery tests remain
the source of truth for algorithm behavior.

## 21. Test the paper-fidelity backends

The fidelity track is intentionally optional and deterministic. The real RCAN and GICA networks are
tested separately in section 22.

Run the focused backend tests:

```bash
python -m pytest tests/test_fidelity_backends.py -q
```

Run the RCAN-style/contextual CLI path:

```bash
python -m pss.cli demo \
  --image data/images/sailboat.png \
  --rect 300 300 60 40 \
  --seed 123 \
  --method rcan_style \
  --inpainting contextual \
  --out fidelity_demo_out
```

Expected output:

```text
Stage 2 exact: True
Stage 3 exact: True
selected_method: rcan_style
```

Run the targeted E18 comparison:

```bash
python -c "import experiments.run_all as r; images=r.load_images(); r.e18_paper_fidelity(images)"
```

E18 should contain 32 rows: 8 images × 4 configurations. The expected configurations are:

```text
telea_integer
contextual_integer
telea_rcan_style
contextual_rcan_style
```

Every row should report `stage3_exact=True` and `contextual_deterministic=True`. RCAN-style rows
also record the stable fixed-point artifact hash.

## 22. Test the RCAN and GICA networks (PyTorch, GPU notebook)

These need PyTorch, so run them in a GPU notebook such as Kaggle with internet on. Clone the
repository, then:

```bash
wget -q http://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip
unzip -q BOSSbase_1.01.zip -d boss
pip -q install gdown
gdown --folder https://drive.google.com/drive/folders/1qbfA5BP9yzdTFFmiOTvYARUYgW1zwBBK -O gica_w
mkdir -p models && cp gica_w/imagenet/hole_benchmark/gen_00430000.pt models/gica_gen.pt
python -m pytest -q tests/test_rcan.py tests/test_gica.py tests/test_guard.py tests/test_pipeline.py
```

Every test should pass. Then run the experiments:

```bash
python experiments/rcan_eval.py                   # E23, E26
python experiments/gica_eval.py                   # E25
python experiments/rcan_bossbase.py --data boss   # E27
pip install onnx onnxruntime
python experiments/export_onnx.py
python experiments/onnx_eval.py same              # E28, one machine
python experiments/train_pass2.py --data boss --overfit
python experiments/train_pass2.py --data boss
python experiments/train_pass2.py --data boss --resume models/rcan_pass2_gray.pt --cosine --seed 1 --steps 100000
python experiments/two_pass_eval.py boss --data boss   # E29
python experiments/two_pass_eval.py bundled            # E29
python experiments/heldout_summary.py                  # E32
python experiments/area_code_eval.py --data boss       # E33
python experiments/area_code_eval.py --summary         # E33 summary from the saved file
pip install lpips
wget -O models/lama_fp32.onnx https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx
python experiments/lama_eval.py bundled                # E30
python experiments/lama_eval.py boss --data boss       # E30
python experiments/ensemble_eval.py --data boss        # E31
```

For the two-machine part of E28, run `python experiments/onnx_eval.py make` on a laptop with
only ONNX Runtime, push `results/E28_shares/`, then run `python experiments/onnx_eval.py check`
in the GPU notebook.

What to check:

- `E23_rcan_compare.csv`: `exact` is `True` on every image; `selected` shows which predictor won
  once the guard bytes are counted.
- `E25_gica_compare.csv`: `exact` is `True` for all three fills; compare `code_bits` and the box
  error, and look at `E25_gica_fill.png`.
- `E26_rcan_guard.csv`: with a GPU, `gpu_pixels_differ_with_guard` is `0` and `gpu_receiver` is
  `exact` on every image. `E26_guard_sweep.csv` shows how many guard bytes each width costs.
- `E27_rcan_bossbase_test.csv`: the printed summary gives RCAN's saving against the best integer
  predictor on the 2,000 test photos, and the CPU vs GPU check on the first 100.
- `E28_onnx_same_machine.csv` and `E28_cross_machine.csv`: every receiver column is `exact`.
- `E29_two_pass_bossbase.csv`: the summary gives `rcan2` against RCAN and the best integer predictor
  (guard included) and the CPU vs GPU check; `E29_two_pass_bundled.csv`: `exact` is
  `True` on every image, and on a GPU machine the extra column `gpu_receiver_rcan2` is `exact`.
- `E33_area_code_bossbase.csv`: the summary shows `rcan2_smaller_bits` 11.22 % below RCAN with one table,
  smaller on all 1,980 photos, and `decoded exactly: 200 of 200`.
- `E30_lama_bundled.csv`: `exact` is `True` for every fill; the printed summaries give box error, PSNR
  and LPIPS per fill, and `E30_lama_fill.png` shows the fills side by side.

To retrain RCAN from scratch (about 5.5 hours on Kaggle's free GPU), first check that it can
overfit one batch, then train:

```bash
python experiments/train_rcan.py --data boss --overfit
python experiments/train_rcan.py --data boss --groups 6 --blocks 10 --steps 60000 --cosine --resume
```
