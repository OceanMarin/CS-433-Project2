# W59 split2 tail-length curve on the W2 base

**Pending.** Screen array `5269479_[0-5%6]` and dependent gate job `5269480` are queued on Kuma (`l40s`, `--qos=academic`).

## Design

This study maps the rest of the `split2` tail-length curve on the frozen W2 base (`d14:4737`, SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`), alongside W41b (`L=25`, `47.76%`), W52 (`L=50`, `50.19%` on `r01–r02` / `48.25%` across `r01–r03`), and W52b (`L=75`). Each soup averages two independent `stack512` lineages uniformly in `float64` via `runs/weight-averaging/soup.py`'s `average()` helper, keeping `2 × (P + L) = 1,516` SFT updates (`2,999,941,072,080,076,800` FLOPs total).

| Arm | Parent updates (`P`) | Parent LR horizon `round(2220*P/1416)` | Tail updates (`L`) | Tail LR horizon `max(150, L)` | Total updates `2*(P+L)` |
|---|---:|---:|---:|---:|---:|
| `t35` | 723 | 1,134 | 35 | 150 | 1,516 |
| `t100` | 658 | 1,032 | 100 | 150 | 1,516 |
| `t150` | 608 | 953 | 150 | 150 | 1,516 |

- **Parent recipe:** `512` positions, microbatch `12`, batch `192`, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, `512.json` complete-row selection + `boundaries.py` (`parent_rows.py`), `init_lr_frac=0.8`, fresh optimizer.
- **Tail recipe:** `192` positions, microbatch `32`, batch `512`, `gsm8k:16,mbpp:8,tinygsm:0.125`, `init_lr_frac=0.4`, LRs `0.3 / 0.008 / 0.02`, fresh optimizer.
- **Evaluations:** Each screen/extend task evaluates both single-lineage ingredients (`tail1`, `tail2` at step `L`) and the merged `soup` on all 638 validation items using the official greedy evaluator (`w5-capture.py`). Any soup with Python Math `< 55%` is flagged.
- **Screen and gate:** Two disjoint-seed soups per arm (`r01`, `r02`) run in `5269479_[0-5%6]`. Dependent gate `5269480` submits a third soup (`r03`) for any arm whose two-soup screen mean is **>= 50.0%**.
- **Disjoint seed blocks (verified against W41b, W51, W51b, W52, W52b, W58):**
  - `t35`: `82101–82104` (`r01`), `82201–82204` (`r02`), `82301–82304` (`r03`)
  - `t100`: `82111–82114` (`r01`), `82211–82214` (`r02`), `82311–82314` (`r03`)
  - `t150`: `82121–82124` (`r01`), `82221–82224` (`r02`), `82321–82324` (`r03`)
  - Within each block `[b+1, b+2, b+3, b+4]`, the first two seeds train `parent1`/`parent2` and the last two train `tail1`/`tail2`.

## Exact checkpoint ledger

- Base `w2` (`d14:4737`): `2,830,116,177,932,451,840` FLOPs
- Single-lineage ingredient (`P + L = 758` updates at 98,304 pos/update): `2,915,028,625,006,264,320` FLOPs
- `split2` soup (`2 × 758 = 1,516` updates): **`2,999,941,072,080,076,800` FLOPs** (`<= 3e18` strict cap, exact integer sum)

## Kuma provenance

- **Scratch root:** `/scratch/bche/cs433-soup-tail-length-9796ab9`
- **Archive hard-links:** `/scratch/bche/results/checkpoints/sft/soup-tail-length/<arm>-r<rep>/` with `SHA256SUMS`
- **Screen array:** `5269479_[0-5%6]` (slots `0–1`: `t35`, `2–3`: `t100`, `4–5`: `t150`; `01:30:00` limit)
- **Dependent gate:** `5269480` (`--dependency=afterok:5269479 --kill-on-invalid-dep=yes`)

## Pending results

Screen results, paired item 95% CIs vs W52 `split2-t50`, subset accuracies, Python Math flags, single-lineage ingredient scores, gate decisions, and SHA-256 receipts will be collected upon completion via:

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-tail-length-9796ab9/runner/collect.sh'
```
