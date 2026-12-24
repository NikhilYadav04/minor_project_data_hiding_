# Testing the new features

A step-by-step guide to verifying **every feature this project added on top of the paper**
(He, Xie, Wang & Zhang, *IEEE Internet of Things Journal*, vol. 13 no. 3, pp. 4564–4577).

`TESTING.md` is the full reproducibility manual for the whole repository. This file is the
short one: eleven features, each with one command you can paste, the output that command actually
produces here, and what to say when a reviewer asks why the feature exists.

Every expected output below was captured on this machine, on this working tree.

---

## Before you start

Three things have to be true, or nothing else in this file works.

**1. The Python suite is green.**

```bash
python -m pytest -q
```

> This repo's pytest prints dot progress only. The whole suite is **138 tests**, and exit code 0 means
> green; anything else prints a `FAILED` list above the dots. Add `-p no:warnings` if the warning block
> at the end distracts you.

**2. The API server is running the *current* code.** This is the one that bites. A server started
before these features existed answers `404` for `/api/analysis/batch` and
`/api/analysis/worked-examples`, and dashboard steps 5 and 6 show "Failed to fetch".

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Then prove it, in another terminal:

```bash
curl -s http://127.0.0.1:8000/openapi.json | python -c "import sys,json; print(sorted(json.load(sys.stdin)['paths']))"
```

```text
['/api/analysis/batch', '/api/analysis/capacity', '/api/analysis/leakage', '/api/analysis/robustness',
 '/api/analysis/runtime', '/api/analysis/worked-examples', '/api/data-hider/embed',
 '/api/data-hider/extract', '/api/health', '/api/jobs/{job_id}', '/api/owner/encode',
 '/api/owner/preview-msa', '/api/receiver/attack', '/api/receiver/recover',
 '/api/receiver/recover-auto', '/api/receiver/verify']
```

If `worked-examples` is missing from that list, you are still talking to the old process. Kill it
and start again — `--reload` only helps a server that was *started* with it.

**3. The dashboard builds and runs.**

```bash
cd web && npm run build && npm run dev
```

Open `http://127.0.0.1:5173`. The navigation shows five steps:
`Owner → Data hider → Receiver → Analysis → Summary`. The batch tables (F8, F9) and worked examples (F10)
are no longer in the menu; use their commands below.

---

## Map: feature → where to test it

| # | Feature | Tier | Command below | Dashboard step | Endpoint | Experiment | Test file |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Choose which shares recover | 1 | F1 | 03 Receiver | `/api/receiver/recover` | E1, E13, E17 | `tests/test_research_extensions.py` |
| 2 | Runtime + complexity fit | 1 | F2 | 04 Analysis | `/api/analysis/runtime` | E6 | `tests/test_runtime.py` |
| 3 | Threshold as a dial (r, n) | 1 | F3 | 01 Owner (r / n) | `/api/owner/encode` | E19 | `tests/test_sharing.py` |
| 4 | Measured under-threshold leakage | 1 | F4 | 04 Analysis | `/api/analysis/leakage` | E9 | `tests/test_leakage.py` |
| 5 | Capacity vs the Eq. 15 ceiling | 2 | F5 | 04 Analysis | `/api/analysis/capacity` | E7 | `tests/test_capacity.py` |
| 6 | Automatic MSA placement | 2 | F6 | 01 Owner (MSA mode) | `/api/owner/preview-msa` | E12 | `tests/test_research_extensions.py` |
| 7 | Robustness + tag strength | 2 | F7 | 04 Analysis | `/api/analysis/robustness` | E20 | `tests/test_robustness.py` |
| 8 | Paper-shaped batch tables | 2 | F8 | 05 Batch tables | `/api/analysis/batch` | E21 | `tests/test_batch.py` |
| 9 | Scheme comparison, one measured row | 3 | F9 | 05 Batch tables | `/api/analysis/batch` | E21 | `tests/test_comparison.py` |
| 10 | The paper's Figures 5 and 6 re-run | 3 | F10 | 06 Worked examples | `/api/analysis/worked-examples` | E22 | `tests/test_worked_examples.py` |
| 11 | Second network and area Huffman tables | - | F11 | 01 Owner (Guessing method, Huffman tables) | `/api/owner/encode` | E29, E32, E33 | `tests/test_two_pass.py`, `tests/test_area_code.py` |

---

## F1 · You choose which shares recover the image  *(Tier 1)*

**In one sentence.** The paper only ever shows "any 3 of 4"; this lets the receiver hand over a
chosen subset, drop bad shares automatically, and report which shares it actually used.

```bash
python -c "from pss.cli import load_gray512 as L; from pss.keys import KeyBundle as K; from pss.pipeline import owner_encode as O, recover_available as R; import numpy as np; im=L('data/images/sailboat.png'); k=K(123); o=O(im,(300,300,60,40),k,'auto'); m=str(o.stats['method']); s=o.final_shares; img,used=R([s[0],s[2],s[3]],k,m,stage=3,indexes=(0,2,3)); print('subset 1,3,4 exact', np.array_equal(img,im), 'used', [i+1 for i in used]); bad=[x.copy() for x in s]; bad[1][0,0]^=0xFF; img,used=R(bad,k,m,stage=3); print('tampered share 2 skipped', 1 not in used, 'exact', np.array_equal(img,im))"
```

```text
subset 1,3,4 exact True used [1, 3, 4]
tampered share 2 skipped True exact True
```

**Whole-flow version** — this also proves every 3-of-4 combination works, not just one:

```bash
python verify_flow.py data/images/sailboat.png
```

```text
2. Every 3-share combination recovers all stages exactly
  [PASS] shares [1, 2, 3]: Stage 1, 2, 3 exact
  [PASS] shares [1, 2, 4]: Stage 1, 2, 3 exact
  [PASS] shares [1, 3, 4]: Stage 1, 2, 3 exact
  [PASS] shares [2, 3, 4]: Stage 1, 2, 3 exact
...
Result: 13/13 checks passed. Images saved in N:\Dev\Minor\verify_out
```

**Dashboard.** Owner → pick an image → *Create shares*. Go to Receiver, untick one share (or tick a
subset), choose Stage 3, recover. The verdict line reads `Stage 3 recovered exactly · used 1, 2, 3 ·
withheld 4`.

**If it fails.** `InsufficientSharesError: need 3 valid shares` means you handed over fewer than `r`
shares or a wrong seed — that is the feature working, not breaking.

---

## F2 · Runtime measured, and the paper's complexity claim checked  *(Tier 1)*

**In one sentence.** The paper claims linear phases but never times anything; this measures each
phase and fits both of the paper's complexity models to a real size sweep.

```bash
python -c "from pss.runtime import scaling_curve as s; c=s(); print([(r['size'], round(r['encode_ms'],1)) for r in c['rows']], c['model_exponents'])"
```

```text
[(128, 21.8), (256, 42.1), (512, 163.1)] {'O(n)': 1.0000000000000002, 'O(n log2 n)': 1.0906425198461762}
```

**What to read.** `O(n)` fits with exponent ≈ 1.000; the `O(n log²n)` model fits worse (1.09), so
the paper's linear claim survives contact with a stopwatch. **The millisecond numbers move between
runs and machines — only the exponents are the result.** For stable figures use the recorded sweep:

```bash
python -c "import pandas as pd; print(pd.read_csv('results/E6_scaling.csv')[['size','pixels','encode_ms','stage3_ms']].to_string(index=False))"
```

```text
 size  pixels  encode_ms  stage3_ms
  128   16384   13.83505   19.78240
  256   65536   46.14580   73.69235
  512  262144  180.97990  282.54505
 1024 1048576  780.12270 1097.66315
```

That is 0.84 → 0.70 → 0.69 → 0.74 ms per kilopixel: flat, which is what linear means. Per-phase
breakdown (inpaint, predict, compress, share, embed) is in `results/E6.csv`; a typical 512×512
owner encode is ~181 ms and a full Stage-3 recovery ~283 ms.

**Dashboard.** Analysis → *Runtime*. The phase bars and the two fitted exponents come from the same
`pss/runtime.py`.

---

## F3 · The threshold is a dial, not a fixed 3-of-4  *(Tier 1)*

**In one sentence.** Any `(r, n)` can be encoded and recovered, and changing it is proven not to
disturb the quality or the embedding rate.

```bash
python -c "import pandas as pd; d=pd.read_csv('results/E19.csv'); print('schemes', d.scheme.nunique(), 'subsets tested', int(d.subsets_tested.sum()), 'exact', int(d.subsets_exact.sum()), 'refusals all true', bool(d.below_threshold_rejected.all()))"
```

```text
schemes 6 subsets tested 288 exact 288 refusals all true True
```

Schemes are (3, 4), (2, 3), (3, 5), (2, 5), (4, 5), (5, 8). `results/E19.csv` also carries
`bpp_free_vs_3_4`, so this shows the part that matters:

```bash
python -c "import pandas as pd; d=pd.read_csv('results/E19.csv'); print(d.groupby('scheme').agg(tested=('subsets_tested','sum'), exact=('subsets_exact','sum'), max_shift=('bpp_free_vs_3_4','max'), kb_per_image=('total_storage_kb','first'), kb_per_share=('share_kb','first')).to_string())"
```

```text
        tested  exact  max_shift  kb_per_image  kb_per_share
scheme
(2, 3)      24     24        0.0         768.0         256.0
(2, 5)      80     80        0.0        1280.0         256.0
(3, 4)      32     32        0.0        1024.0         256.0
(3, 5)      80     80        0.0        1280.0         256.0
(4, 5)      40     40        0.0        1280.0         256.0
(5, 8)      32     32        0.0        2048.0         256.0
```

**Say this:** *288 of 288 allowed subsets recovered byte for byte, every short subset was refused,
and moving away from (3, 4) changed the free embedding room by 0.000000 bpp. The threshold is a
storage-versus-quorum decision the owner can actually make.*

**Dashboard.** Owner → set *shares* `n` and *threshold* `r` → create. Then Receiver → supply any `r`
of them.

---

## F4 · What a thief really learns without enough shares  *(Tier 1)*

**In one sentence.** Instead of quoting "information-theoretically secure", enumerate every pixel
pair the held shares still allow, and score the attacker's best guess against painting the image
flat gray.

```bash
python -c "from pss.cli import load_gray512 as L; from pss.keys import KeyBundle as K; from pss.pipeline import owner_encode as O; from pss.leakage import lr_shortfall as S; o=O(L('data/images/sailboat.png'),(300,300,60,40),K(123),'med'); r=S(o.final_shares,K(123),o.masked[0::2,0::2].reshape(-1),held=(0,1),sample=512); print({k:r[k] for k in ('candidates_per_pair','pairs_fully_determined','guess_psnr','flat_gray_psnr','candidates_after_extra_share_max','extra_share_secret_correct')})"
```

```text
{'candidates_per_pair': 256, 'pairs_fully_determined': 0, 'guess_psnr': 22.126392639597967,
 'flat_gray_psnr': 22.126392639597967, 'candidates_after_extra_share_max': 1,
 'extra_share_secret_correct': True}
```

**What each number means.**

- `candidates_per_pair 256` out of a `65536`-value pair space = **0.39 % of the possibilities left**.
- `pairs_fully_determined 0` — not one pixel pair is pinned down by two shares.
- `guess_psnr == flat_gray_psnr`, to the last digit — the best possible attack scores exactly as well
  as giving up and filling the canvas with gray. **This is the sentence to say out loud.**
- `candidates_after_extra_share_max 1`, `extra_share_secret_correct True` — the third share collapses
  everything to the true value.

The recorded eight-image version (4,096 pairs each) is `results/E9.csv`; all eight agree.

**Dashboard.** Analysis → *Leakage*. It reports held shares, candidate count, secret entropy
(8.0 bits per pair = maximum) and what one extra share resolves.

---

## F5 · How much secret data fits, as the hidden region grows  *(Tier 2)*

**In one sentence.** Eq. 15 says seven of every eight share bits are usable; this re-encodes each
image at eleven protected areas and checks both the ceiling and the per-pixel price.

```bash
python -c "from pss.cli import load_gray512 as L; from pss.keys import KeyBundle as K; from pss.capacity import capacity_envelope as C; e=C(L('data/images/sailboat.png'),K(2026),'edge_directed',fractions=(0.0,0.1,0.5),verify=False)['rows']; print([(r['protected_percent'], r['free_bytes'], r['bpp_paper']) for r in e])"
```

```text
[(0.0, 192828, 5.8851318359375), (10.0, 180368, 5.5048828125), (50.0, 130241, 3.975128173828125)]
```

Full recorded sweep (88 encodes, all exact) in `results/E7.csv`, averaged over the eight images:

```bash
python -c "import pandas as pd; d=pd.read_csv('results/E7.csv'); print(d.groupby('protected_percent').agg(bpp_free=('bpp_free','mean'), msa_cost_bpp=('msa_cost_bpp','mean'), peak_bpp=('bpp_paper','max'), all_exact=('exact', lambda s: bool(s.all()))).to_string())"
```

```text
                    bpp_free  msa_cost_bpp  peak_bpp  all_exact
protected_percent
0.0                5.515102      0.000000  5.885132       True
0.5                5.494377      0.020264  5.865082       True
2.0                5.437325      0.080261  5.806488       True
5.0                5.323055      0.200928  5.689362       True
10.0               5.139645      0.401947  5.504883       True
20.0               4.780914      0.803345  5.110016       True
35.0               4.261768      1.404053  4.529724       True
50.0               3.774170      2.000977  3.975128       True
70.0               3.107807      2.807129  3.297150       True
85.0               2.590714      3.406982  2.702759       True
96.5               2.226940      3.860718  2.241943       True
```

**The three results worth quoting.**

- Peak rate **5.8851 bpp**, never above Eq. 15's **7 bpp** ceiling.
- Each protected pixel costs **4.0036 bits** of embedding room; Eq. 15 predicts **4**. A 0.09 % miss.
- Free room stays **above the paper's 5 bpp mark until the MSA covers 10 %** of the image; at 96.5 %
  it is still 2.2269 bpp, and every configuration still recovers exactly.

**Dashboard.** Analysis → *Capacity*. Also try Owner with a huge MSA rectangle and watch the header
room shrink — same math, live.

---

## F6 · The machine picks the hidden box — and fails honestly  *(Tier 2)*

**In one sentence.** Three automatic selectors (texture, edges, Itti–Koch saliency) choose where the
sensitive area goes, and the choice is scored against a hand annotation of all eight images.

```bash
python -c "import json; from pss.cli import load_gray512 as L; from pss.msa import select_adaptive_rect as S, rect_iou as I, saliency_mass as M; im=L('data/images/sailboat.png'); b=json.load(open('data/reference_msa.json'))['images']['sailboat']; ref=(b['top'],b['left'],60,40); [print(m, S(im,m,60,40), 'IoU', round(I(S(im,m,60,40),ref),3), 'mass', round(M(im,S(im,m,60,40)),4)) for m in ('texture','edge','saliency')]; print('human', ref, 'mass', round(M(im,ref),4))"
```

```text
texture (48, 112, 60, 40) IoU 0.0 mass 0.0373
edge (416, 240, 60, 40) IoU 0.0 mass 0.0366
saliency (64, 128, 60, 40) IoU 0.0 mass 0.0409
human (90, 355, 60, 40) mass 0.0228
```

**Why IoU 0.0 is a result, not a bug.** The saliency box captures **0.0409** of the image's total
saliency against the human box's **0.0228** — about **1.8× more** — so the rule is doing exactly what
it was built to do. It still protects a region nobody would choose. Across all eight images the mean
IoU is **0.067**, best case 0.304, agreement on **0 of 8**.
**Say: *salient is not sensitive* — a proxy for importance is not importance, so the owner must
confirm the box.** That is a stronger claim than "our auto-MSA works".

**Dashboard.** Owner → *MSA mode*: `manual / auto texture / auto edge / auto saliency`. Switching
mode moves the overlay rectangle live; capacity is held constant so only placement changes.

---

## F7 · More than one damaged share, and the real strength of the tag  *(Tier 2)*

**In one sentence.** The paper tests a single bad share; this damages every subset of up to `n-1`
shares, and states what the 64-bit integrity tag can and cannot resist.

```bash
python -c "from pss.cli import load_gray512 as L; from pss.keys import KeyBundle as K; from pss.pipeline import owner_encode as O; from pss.robustness import tag_strength as T; im=L('data/images/sailboat.png'); k=K(123); o=O(im,(300,300,60,40),k,'med'); print(T(o.final_shares[0],0,k))"
```

```text
{'tag_bits': 64, 'guess_trials': 2048, 'guess_accepts': 0, 'expected_accepts': 1.1102230246251565e-16,
 'blind_guess_success': 5.421010862427522e-20, 'birthday_search_attempts': 4294967296,
 'replayed_tag_rejected': True}
```

Recorded sweep, `results/E20.csv` (one row per damaged-share subset):

```bash
python -c "import pandas as pd; d=pd.read_csv('results/E20.csv'); print(d.groupby('damaged_count').agg(subsets=('image','size'), exact=('stage3_exact','sum'), refused=('enough_shares', lambda s: (s.astype(str)=='False').sum()), in_scope=('in_scope_tampers','sum'), missed=('in_scope_missed','sum'), out_of_scope=('out_of_scope_tampers','sum'), clean_rejected=('clean_rejected','sum')).to_string())"
```

```text
               subsets  exact  refused  in_scope  missed  out_of_scope  clean_rejected
damaged_count
0                    8     8        0         0       0             0               0
1                   32    32        0        21       0            11               0
2                   48    30       18        63       0            33               0
3                   32     6       26        63       0            33               0
```

The blind-guess trials per share are in `results/E20_tags.csv`: `guess_accepts` 0 in every row and
`replayed_tag_rejected` True in every row.

**Three sentences to have ready.**

1. One bad share is forgiven (32 of 32 exact); two bad shares is where it stops — only four subsets
   keep three clean shares, and the rest are refused rather than silently degraded.
2. Of **147** tampers that reached bytes the tag covers, **0** slipped through. **77** edits landed on
   pixels the receiver never reads — the tag guards the extracted message, not the raw share, and
   recovery stayed byte-exact in every one of those.
3. **The tag size:** it is a keyed BLAKE2s digest of 64 bits. Blind guessing succeeded 0 times, and a
   *chosen-message* collision needs about 2^32 attempts. It was 32 bits at first and was widened.

**Dashboard.** Analysis → *Robustness*. Receiver → *Verify* shows a single tampered share being
rejected and excluded.

---

## F8 · Every image, printed in the paper's own table shape  *(Tier 2)*

**In one sentence.** One full pipeline pass per image, columns in the order the paper publishes them,
with the paper's quoted rate beside the rate measured here.

```bash
python -c "import pandas as pd; d=pd.read_csv('results/E21.csv'); print(d[['image','bpp_paper','quoted_bpp','bpp_delta','stage3_exact','tampered_recovery_exact']].to_string(index=False)); print('mean', round(d.bpp_paper.mean(),4))"
```

```text
   image  bpp_paper  quoted_bpp  bpp_delta  stage3_exact  tampered_recovery_exact
 airplane     5.1654      5.4867    -0.3213          True                     True
  baboon     5.3591      5.1466     0.2125          True                     True
    boat     5.7065      5.0487     0.6578          True                     True
  couple     5.1693      5.1721    -0.0028          True                     True
  elaine     5.1765      5.1708     0.0057          True                     True
     man     5.0586      5.4330    -0.3744          True                     True
 peppers     5.2117      5.0868     0.1249          True                     True
sailboat     5.7526      5.2857     0.4669          True                     True
mean 5.325
```

**The honest headline.** Measured average **5.3250 bpp** against the paper's published **5.2288** —
**+0.0962 bpp**. Per-image gaps range from 0.0028 to 0.6578 bpp, which is expected: these are public
substitute photographs with a fixed 60×40 annotated window, not the paper's images. What the table
tests is whether an independent implementation lands in the same regime on **all eight at once**.

Second table (security metrics), same file:

```bash
python -c "import pandas as pd; d=pd.read_csv('results/E21.csv'); print(d[['image','share_entropy','npcr','uaci','masked_psnr','encode_ms']].to_string(index=False))"
```

Share entropy 7.9993 of an ideal 8; NPCR 99.6105 % against the ideal 99.6094 % (Eq. 20); UACI
31.38 % against 33.46 % (Eq. 21) — the UACI miss is documented, not hidden.

**Dashboard.** Step **05 Batch tables** — no upload needed, it runs the bundled corpus. Takes ~20 s.

---

## F9 · The paper's comparison table, with exactly one measured row  *(Tier 3)*

**In one sentence.** Table III compares nine other schemes; none of them is reimplemented here, so the
table labels which rates are quoted and which are ours, and each Table IV property now carries the
experiment that backs our cell.

```bash
python -c "from pathlib import Path as P; from pss.batch import batch_evaluation as B, load_bundled_images as I, load_reference_msas as R; from pss.comparison import comparison as C; c=C(B(I(P('.')),R(P('.')))['rows']); [print(f['property'],'->',f['measured'],'[',f['evidence'],']') for f in c['features'][:3]]; print(c['rates'][-1])"
```

```text
Sharing domain -> share bytes span 0 to 255, so no value has to be reserved for overflow [ E3, E15, E21 ]
Relation inside a pair or block -> mean absolute adjacent correlation 0.0191 over both directions [ E3, E21 ]
Randomness of the shares -> entropy 7.9993 bits, NPCR 99.6105 % against the 99.6094 % ideal [ E3, E21 ]
{'scheme': 'This implementation', 'bpp': 5.325, 'source': 'E21, 8 images measured', 'ours': True}
```

> This command runs all eight images end to end: give it about a minute.

**The one-sided rule.** Eleven rate rows: nine competitor averages **quoted** from the paper's Table
III, one for the paper's own scheme (5.2288), and one measured here (5.3250). Our number sits above
the strongest competitor's 4.3072 — the paper's claim that this family is the high-capacity one holds.
The chart, the generated report and the API verdict all mark quoted rows as quoted, so nobody can
mistake a copied bar for a reproduced one.

**If a reviewer asks "did you re-run their code?"** — No, and the table says so on its face. That is
why the honest answer is a labelled one-sided table rather than a confident-looking comparison.

---

## F10 · The paper's own Figures 5 and 6, re-run digit by digit  *(Tier 3)*

**In one sentence.** Figure 5's (3, 4) sharing example and Figure 6's 2×4 expansion example are pushed
through this project's real `share_pairs`, `residual_sequence`, Huffman coder and `expand_share` —
nothing is copied out of the PDF.

```bash
python -c "from pss.worked_examples import worked_examples as w; s=w()['summary']; print(s['checks'], s['exact'], s['paper_slips'], s['conventions'], s['field_polynomial'])"
```

```text
18 13 3 2 0x11d
```

18 printed quantities checked → **13 reproduce unchanged**, **2 differ only by a stated convention**,
**3 disagree**.

The three disagreements, and the two conventions:

```bash
python -c "from pss.worked_examples import worked_examples as w; [print(c['example'],'|',c['quantity'],'| paper',c['paper_prints'],'| ours',c['this_implementation']) for c in w()['checks'] if c['kind'] != 'exact']"
```

```text
Fig. 5 | four-share column, share 2 | paper 236 151 | ours 202 151
Fig. 5 | four-share column, share 4 | paper 236 208 | ours 19 208
Fig. 6 | sequence order this project uses | paper -1 4 -5 4 1 -4 -1 -3 1 0 -2 2 | ours -1 -5 4 4 1 -4 -1 1 0 -3 -2 2
Fig. 6 | decimal byte string | paper 162 49 79 165 22 0 | ours 162 56 167 210 139 0
Fig. 6 | this project's own compressed stream | paper 45 payload bits | ours 1610 bits
```

- **Slip 1.** Figure 5's stacked four-share column prints 236 twice where the figure's *own* share
  equations give 202 and 19. Our `share_pairs` reproduces the equations (`236 202 53 19` and
  `97 151 38 208`, both exact) and therefore disagrees with the column.
- **Slip 2.** Figure 6's decimal byte string is its printed 45-bit indicator line with the third
  symbol written `0011` instead of `00111`. Pack it as printed (45 bits) → `162 56 167 210 139 0`;
  pack the 44-bit variant → `162 49 79 165 22 0`, which is exactly what the figure prints. One stray
  bit is the whole error.
- **Conventions, not disagreements.** This project orders the residual block-major instead of
  row-major (same twelve symbols, same compressed length), and its Huffman stream carries the code
  table so a decoder needs no side channel (1,610 bits, of which the payload is the same 45).

Everything else came out cell for cell: the LR image `73 76 77 78`, the 12-symbol prediction-error
sequence, the 45-bit indicator line, **all three 4×4 share grids**, Eq. 15's **14 slots / 14 filled**,
and the masked image rebuilt from LR + residual.

```bash
python -c "from pss.worked_examples import worked_examples as w; f=w()['figure6']; print(f['sequence_matches'], f['encrypted_match'], f['final_match'], f['embedded_match'], f['masked_rebuilt_exact'], f['used_slots'], '/', f['capacity_slots'])"
```

```text
True True True True True 14 / 14
```

**Dashboard.** Step **06 Worked examples** — five byte grids, the printed-vs-computed tables, an 18-row
badge list, and the changed bytes highlighted in amber. Nothing to upload; press *Run again*.

**Regenerate the artefacts:**

```bash
python -c "import experiments.run_all as r; r.e22_worked_examples()"
```

writes `results/E22.csv` and `figures/E22_worked_examples.png`.

---

## F11 · A second network and Huffman tables by area

**In one sentence.** Prediction is done in two passes with a second trained network, and smooth and detailed
areas get their own Huffman tables, so the code is 11.22 % smaller than RCAN with one table on 1,980 photos.

```bash
python experiments/area_code_eval.py --summary
python verify_flow.py data/images/couple.png --method rcan2 --coding areas
```

The first command reads the saved E33 results: look for `rcan2_smaller_bits` with `11.22% smaller, on 1980
images`. The second runs the whole system with both additions and should pass 13 of 13 checks. Use
`--coding single` to compare with the paper's one-table format.

**Dashboard.** Owner → *Guessing method* and *Huffman tables*. Create shares with each table choice and
compare *Free space for notes*.

---

## The 15-minute smoke run

In order, with what each step should prove:

```bash
python -m pytest -q                                              # 138 dots, exit 0
python verify_flow.py data/images/sailboat.png                   # 13/13 checks passed
python -c "from pss.worked_examples import worked_examples as w; s=w()['summary']; print(s['checks'], s['exact'], s['paper_slips'], s['conventions'], s['field_polynomial'])"   # 18 13 3 2 0x11d
python -c "import pandas as pd; d=pd.read_csv('results/E19.csv'); print(d.scheme.nunique(), int(d.subsets_tested.sum()), int(d.subsets_exact.sum()))"                          # 6 288 288
python -c "import pandas as pd; d=pd.read_csv('results/E21.csv'); print(round(d.bpp_paper.mean(),4), round(d.quoted_bpp.mean(),4))"                                            # 5.325 5.2288
cd web && npm run build                                          # ✓ built
```

## Regenerating everything from scratch

```bash
python experiments/run_all.py
```

Prints `Wrote E1-E22 experiment files, final_report.md, and final_manifest.json` and rewrites every
`results/*.csv`, `figures/*.png`, `FINAL_REPORT.md` and `results/final_manifest.json`. The manifest's
`checks` block holds every recorded assertion; the boolean ones are `True` and the numeric ones carry
their measured value, so asking for failures is the fast glance:

```bash
python -c "import json; c=json.load(open('results/final_manifest.json'))['checks']; print([k for k,v in c.items() if v is False])"
```

```text
[]
```

An empty list means nothing the suite asserts came out false. To see the headline numbers instead:

```bash
python -c "import json; m=json.load(open('results/final_manifest.json')); print(m['experiments']); print({k:m['checks'][k] for k in ('e22_checks','e22_exact','e22_paper_slips','e22_conventions')})"
```

```text
['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11', 'E12', 'E13', 'E14', 'E15', 'E16', 'E17', 'E18', 'E19', 'E20', 'E21', 'E22']
{'e22_checks': 18, 'e22_exact': 13, 'e22_paper_slips': 3, 'e22_conventions': 2}
```

---

## Known caveats to raise *before* a professor does

| Topic | The honest position |
| --- | --- |
| Trained models | The authors' RCAN weights are not public, so RCAN was trained here at the paper's 6 x 10 size. GICA and LaMa use public pretrained weights. Savings are measured against this RCAN, not the authors'. |
| Test images | The eight bundled images are public substitutes, not the paper's. Per-image bpp gaps of a few tenths of a bit are expected. |
| Competitor schemes | Nine Table III rates are quoted, not re-run. Only "This implementation" was measured (F9). |
| UACI | 31.38 % measured against Eq. 21's 33.46 % ideal. NPCR and entropy both land on target; the UACI gap is reported, not smoothed over. |
| Integrity tag | 64-bit keyed digest: 0 blind guesses accepted, replay rejected (F7). |
| Auto MSA | Saliency agrees with the hand annotation on 0 of 8 images. That is the finding, and it is why the owner still confirms the box (F6). |
| Figure slips | Three printed quantities in Figures 5–6 disagree with the figures' own arithmetic. Nothing is corrected or quietly re-derived; they are shown as printed (F10). |
| Colour | Grayscale only, as in the paper's 512×512 evaluation. |
