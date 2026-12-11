# W59 split2 tail-length curve on the W2 base

**Verdict: all three `split2` tail-length arms (`t35`, `t100`, `t150`) were screened out below the `>= 50.0%` gate and none beat W52 `split2-t50` (`48.25%` across `r01–r03`; `50.19%` on `r01–r02`).** `t100` led the three new points at **47.72%** (`−0.53 pp` vs W52 `r01–r03`, paired item 95% CI `[−2.93, +1.90]`; `−2.47 pp` vs W52 `r01–r02`, CI `[−5.05, +0.09]`), followed by `t35` at **46.71%** (`−1.54 pp` vs `r01–r03`, CI `[−3.90, +0.82]`; `−3.48 pp` vs `r01–r02`, CI `[−5.96, −0.99]`) and `t150` at **43.17%** (`−5.08 pp` vs `r01–r03`, CI `[−7.57, −2.63]`; `−7.02 pp` vs `r01–r02`, CI `[−9.62, −4.43]`). Single-lineage ingredients averaged `41.11%` (`t35`), `40.30%` (`t100`), and `39.65%` (`t150`), so two-lineage uniform averaging added `+5.60 pp`, `+7.42 pp`, and `+3.52 pp`, respectively. No soup triggered the Python Math `< 55%` flag (`0/6` flagged; `65.00%–69.50%`).

## Design

This study maps the rest of the `split2` tail-length curve on the frozen W2 base (`d14:4737`, SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`), alongside W41b (`L=25`, `47.76%`), W52 (`L=50`, `50.19%` on `r01–r02` / `48.25%` across `r01–r03`), and W52b (`L=75`). Each soup averages two independent `stack512` lineages uniformly in `float64` via `runs/weight-averaging/soup.py`'s `average()` helper, keeping `2 × (P + L) = 1,516` SFT updates (`2,999,941,072,080,076,800` FLOPs total).

| Arm | Parent updates (`P`) | Parent LR horizon `round(2220*P/1416)` | Tail updates (`L`) | Tail LR horizon `max(150, L)` | Total updates `2*(P+L)` |
|---|---:|---:|---:|---:|---:|
| `t35` | 723 | 1,134 | 35 | 150 | 1,516 |
| `t100` | 658 | 1,032 | 100 | 150 | 1,516 |
| `t150` | 608 | 953 | 150 | 150 | 1,516 |

- **Parent recipe:** `512` positions, microbatch `12`, batch `192`, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, `512.json` complete-row selection + `boundaries.py` (`parent_rows.py`), `init_lr_frac=0.8`, fresh optimizer.
- **Tail recipe:** `192` positions, microbatch `32`, batch `512`, `gsm8k:16,mbpp:8,tinygsm:0.125`, `init_lr_frac=0.4`, LRs `0.3 / 0.008 / 0.02`, fresh optimizer.
- **Evaluations:** Each task evaluated both single-lineage ingredients (`tail1`, `tail2` at step `L`) and the merged `soup` on all 638 validation items using the official greedy evaluator (`w5-capture.py`).
- **Disjoint seed blocks (verified against W41b, W51, W51b, W52, W52b, W58):**
  - `t35`: `82101–82104` (`r01`), `82201–82204` (`r02`), `82301–82304` (`r03`, screened out)
  - `t100`: `82111–82114` (`r01`), `82211–82214` (`r02`), `82311–82314` (`r03`, screened out)
  - `t150`: `82121–82124` (`r01`), `82221–82224` (`r02`), `82321–82324` (`r03`, screened out)

## Screen results

Reference comparator W52 `w2-split2-t50`: full three-replicate (`r01–r03`) mean **48.25%** (SD `3.38 pp`; Arithmetic `75.50%`, GSM8K Easy `43.76%`, Python Math `67.50%`, MBPP Easy `6.23%`); screen two-replicate (`r01–r02`) mean **50.19%** (Arithmetic `82.75%`, GSM8K Easy `43.20%`, Python Math `68.75%`, MBPP Easy `6.04%`).

### Per-soup and single-lineage ingredient scores

| Soup | Parent seeds | Tail seeds | Tail 1 | Tail 2 | Soup Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Python Math <55% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| W52 `split2-t50-r01` | — | — | — | — | 50.56% | 85.50% | 42.86% | 69.50% | 4.40% | Pass |
| W52 `split2-t50-r02` | — | — | — | — | 49.81% | 80.00% | 43.54% | 68.00% | 7.69% | Pass |
| W52 `split2-t50-r03` | — | — | — | — | 44.37% | 61.00% | 44.90% | 65.00% | 6.59% | Pass |
| `t35-r01` | `[82101, 82102]` | `[82103, 82104]` | 41.90% | 44.80% | 45.50% | 70.00% | 41.50% | 65.00% | 5.49% | Pass |
| `t35-r02` | `[82201, 82202]` | `[82203, 82204]` | 41.81% | 35.94% | 47.92% | 86.00% | 35.37% | 67.00% | 3.30% | Pass |
| `t100-r01` | `[82111, 82112]` | `[82113, 82114]` | 41.09% | 39.53% | 48.69% | 77.50% | 42.18% | 68.50% | 6.59% | Pass |
| `t100-r02` | `[82211, 82212]` | `[82213, 82214]` | 40.48% | 40.11% | 46.74% | 71.50% | 45.58% | 65.50% | 4.40% | Pass |
| `t150-r01` | `[82121, 82122]` | `[82123, 82124]` | 42.15% | 37.67% | 43.33% | 52.00% | 43.54% | 69.00% | 8.79% | Pass |
| `t150-r02` | `[82221, 82222]` | `[82223, 82224]` | 41.76% | 37.03% | 43.01% | 62.50% | 36.73% | 69.50% | 3.30% | Pass |

### Arm summaries vs W52 `split2-t50`

| Arm | n | Metric | Soup Mean | Ingredient Mean | Δ vs W52 all3 (pp) | Paired item CI vs all3 | Δ vs W52 r12 (pp) | Paired item CI vs r12 | Soup SD (pp) | Python Math <55% |
|---|---:|---|---:|---:|---:|---|---:|---|---:|---|
| `t35` | 2 | Overall | 46.71% | 41.11% | −1.54 | [−3.90, +0.82] | −3.48 | [−5.96, −0.99] | 1.71 | Pass (0/2) |
| `t35` | 2 | Arithmetic | 78.00% | 59.25% | +2.50 | [−1.92, +6.92] | −4.75 | [−9.50, +0.00] | 11.31 | — |
| `t35` | 2 | GSM8K Easy | 38.44% | 35.88% | −5.33 | [−11.34, +0.57] | −4.76 | [−10.88, +1.36] | 4.33 | — |
| `t35` | 2 | Python Math | 66.00% | 65.75% | −1.50 | [−6.17, +3.00] | −2.75 | [−7.75, +2.00] | 1.41 | — |
| `t35` | 2 | MBPP Easy | 4.40% | 3.57% | −1.83 | [−5.31, +1.83] | −1.65 | [−4.95, +2.20] | 1.55 | — |
| `t100` | 2 | Overall | 47.72% | 40.30% | −0.53 | [−2.93, +1.90] | −2.47 | [−5.05, +0.09] | 1.38 | Pass (0/2) |
| `t100` | 2 | Arithmetic | 74.50% | 54.88% | −1.00 | [−6.00, +4.08] | −8.25 | [−13.25, −3.00] | 4.24 | — |
| `t100` | 2 | GSM8K Easy | 43.88% | 37.07% | +0.11 | [−5.33, +5.44] | +0.68 | [−5.44, +6.46] | 2.41 | — |
| `t100` | 2 | Python Math | 67.00% | 63.50% | −0.50 | [−5.25, +4.25] | −1.75 | [−6.75, +3.25] | 2.12 | — |
| `t100` | 2 | MBPP Easy | 5.49% | 5.77% | −0.73 | [−4.76, +3.30] | −0.55 | [−4.95, +3.30] | 1.55 | — |
| `t150` | 2 | Overall | 43.17% | 39.65% | −5.08 | [−7.57, −2.63] | −7.02 | [−9.62, −4.43] | 0.23 | Pass (0/2) |
| `t150` | 2 | Arithmetic | 57.25% | 50.50% | −18.25 | [−24.00, −12.58] | −25.50 | [−31.50, −19.50] | 7.42 | — |
| `t150` | 2 | GSM8K Easy | 40.14% | 34.69% | −3.63 | [−9.41, +2.15] | −3.06 | [−9.18, +3.06] | 4.81 | — |
| `t150` | 2 | Python Math | 69.25% | 67.38% | +1.75 | [−2.33, +5.83] | +0.50 | [−3.75, +4.75] | 0.35 | — |
| `t150` | 2 | MBPP Easy | 6.04% | 6.04% | −0.18 | [−4.03, +3.85] | +0.00 | [−4.40, +4.40] | 3.89 | — |

## Extension gate (`>= 50.0%`)

Dependent gate `5269480` (`afterok:5269479`) evaluated all three two-soup screen means:
- **`t35`:** `46.71%` (`178517/382200`) — **SCREENED OUT**
- **`t100`:** `47.72%` (`243171/509600`) — **SCREENED OUT**
- **`t150`:** `43.17%` (`659983/1528800`) — **SCREENED OUT**

## Exact checkpoint ledger

- Base `w2` (`d14:4737`): `2,830,116,177,932,451,840` FLOPs
- Single-lineage ingredient (`P + L = 758` updates at 98,304 pos/update): `2,915,028,625,006,264,320` FLOPs
- `split2` soup (`2 × 758 = 1,516` updates): **`2,999,941,072,080,076,800` FLOPs** (`<= 3e18` strict cap, exact integer sum)

## Kuma provenance, SHA-256 receipts, and reproduction

- **Scratch root:** `/scratch/bche/cs433-soup-tail-length-9796ab9`
- **Screen array:** `5269479_[0-5%6]` (all 6 tasks `COMPLETED`, `0:0`, `00:43:27`–`00:45:04` each)
- **Dependent gate:** `5269480` (`COMPLETED`, `0:0`, `00:00:09`)
- **Archive hard-links (`/scratch/bche/results/checkpoints/sft/soup-tail-length/`):**
  - `b4b6b24eb7688f8a32dc6680681a754ab636f41a69345c257c6ab06bd6ae20ab` `t35-r01/model_000000.pt`
  - `608df1f0f12d7a1013ba365785ea98352a4f32b8cdb968930fb4e1e4fb61b13b` `t35-r01/meta_000000.json`
  - `5c54c1bdeccfdd8e4e3ddda972698194dbbd26889e42395fb06c7eaf6347ecd7` `t35-r02/model_000000.pt`
  - `74a3baf8d2fddad375bc8df760544c042046311dc3ff71dd6d39c56f6da37293` `t35-r02/meta_000000.json`
  - `14a3f9381a6dadf4c51fcc24539fba54cafc5e4cfb53c94caea64083cf1df130` `t100-r01/model_000000.pt`
  - `c84ed1b2883218943f293502921d1d41b3cef74588324734a62e11d5d46d9df8` `t100-r01/meta_000000.json`
  - `bf0010c256f909c632d3a24d3fa2a1fc61bf77236982783bfeb8927b46ff3b44` `t100-r02/model_000000.pt`
  - `419a47a82f3688c26920a4598235374dade1e9bce09f6af7da0ef9b973755796` `t100-r02/meta_000000.json`
  - `b6e6a34330a8ce3f1f0858da3d48c1b6526975adbc8b721b39fae16b27ce0cec` `t150-r01/model_000000.pt`
  - `d4231bfd7731c34d7fd7a58293278969f26d65099fdcc3c03f17da46e1b86b34` `t150-r01/meta_000000.json`
  - `838ee4c731118fd3cbbf0a44b3298c1de7a7f419296ec6f045a30232757a8ecf` `t150-r02/model_000000.pt`
  - `23b3e56e7a55f1c65c7fbbd103a7d858ec2b4d64e03741e43d39dd4ffda9bc7f` `t150-r02/meta_000000.json`

Reproduce report collection on Kuma:

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-tail-length-9796ab9/runner/collect.sh'
```
