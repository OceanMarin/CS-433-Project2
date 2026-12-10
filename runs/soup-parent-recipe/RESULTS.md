# W58 split2-t50 parent recipes on the seed-123 base

**Verdict: all three `split2-t50` parent-recipe arms on `s123` were screened out at the `>= 50.0%` gate and trailed W52 `w2-split2-t50` (50.19%) by 6.20–7.74 pp.** `stack512-short` scored **43.98%** (**−6.20 pp**, paired item 95% CI `[−8.83, −3.55]`), `rich512` scored **42.57%** (**−7.61 pp**, item CI `[−10.49, −4.76]`), and `stacked` scored **42.45%** (**−7.74 pp**, item CI `[−10.71, −4.81]`). Arithmetic accounted for most of the shortfall (`59.00%–63.75%` vs `82.75%` for W52 `w2-split2-t50`). No soup triggered the Python Math `< 55%` flag (`0/6` flagged; range `56.50%–67.50%`).

## Design

All three arms use the `split2-t50` lineage structure on the frozen seed-123 base `d14-check/d14-20-40-40-s123` (step `4,737`, SHA-256 `42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d`): two independent branches per soup (`708` parent updates + `50` tail updates per branch = `1,516` SFT updates total), uniformly averaged in `float64` via `runs/weight-averaging/soup.py`'s `average()` helper. Every arm trains two disjoint-seed soups as a screen (`r01`, `r02`) and extends to a third soup (`r03`) via dependent gate `5268457` if its two-soup screen mean is **>= 50.0%**.

| Arm | Sequence | Micro / Batch | Parent updates / LR horizon | Parent packing | Parent mixture | Tail (both branches) |
|---|---|---:|---:|---|---|---|
| `stacked` | 256 | 24 / 384 | 708 / 708 | Best-fit packing & clipping (`w5-trainer.py`, exact W34/W38 `stacked`) | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | 192×512 (micro 32), 50 updates, horizon 150, `gsm8k:16,mbpp:8,tinygsm:0.125` |
| `rich512` | 512 | 12 / 192 | 708 / 1,110 | Complete rows (`512.json`) + `boundaries.py` (`parent_rows.py`, W38 `rich512` scaled from 1,416/2,220) | `gsm8k:16,mbpp:48,tinygsm:12,metamathqa:6` | Same standard 50-update tail |
| `stack512-short` | 512 | 12 / 192 | 708 / 708 | Complete rows (`512.json`) + `boundaries.py` (`parent_rows.py`, full warmdown in parent) | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | Same standard 50-update tail |

- **Reference comparators:**
  - **W52 `w2-split2-t50`** (`r01`, `r02` on the W2 base, `stack512` parents at `708 / 1,110` + `50`-update tails): **50.19%** (`50.56%`, `49.81%`; SD `0.53 pp`; Arithmetic `82.75%`, GSM8K Easy `43.20%`, Python Math `68.75%`, MBPP Easy `6.04%`).
  - **W51 `s123-split2`** (**50.04%** on the `s123` base): used `stack512` parents on a **1,149-update** LR horizon (`733` parent updates) with **25-update** tails.
  - *(Note: W52b in `runs/weight-averaging/w52/` covers `s123-split2-t50` with `stack512` (`1,110` horizon) and `split2-t75` on both bases; this study leaves those directories untouched.)*
- **Disjoint seed blocks (verified against W41b, W51, W51b, W52, W52b):**
  - `stacked`: `72101–72104` (`r01`), `72201–72204` (`r02`), `72301–72304` (`r03`, screened out)
  - `rich512`: `72111–72114` (`r01`), `72211–72214` (`r02`), `72311–72314` (`r03`, screened out)
  - `stack512-short`: `72121–72124` (`r01`), `72221–72224` (`r02`), `72321–72324` (`r03`, screened out)
- **Strict runtime & evaluation:** All stages used the W27/W38 deterministic single-L40S adapter (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `math_sdp=True`, `USE_FA3=False`), fresh optimizers, and the official 638-item greedy evaluator (`w5-capture.py`).

## Screen results

### Per-soup validation scores

| Soup | Parent seeds | Tail seeds | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Python Math <55% |
|---|---|---|---:|---:|---:|---:|---:|---|
| W52 `w2-split2-t50-r01` | — | — | 50.56% | 85.50% | 42.86% | 69.50% | 4.40% | Pass |
| W52 `w2-split2-t50-r02` | — | — | 49.81% | 80.00% | 43.54% | 68.00% | 7.69% | Pass |
| `stacked-r01` | `[72101, 72102]` | `[72103, 72104]` | 43.59% | 65.50% | 42.18% | 59.00% | 7.69% | Pass |
| `stacked-r02` | `[72201, 72202]` | `[72203, 72204]` | 41.30% | 52.50% | 40.82% | 62.00% | 9.89% | Pass |
| `rich512-r01` | `[72111, 72112]` | `[72113, 72114]` | 46.07% | 74.00% | 38.78% | 66.00% | 5.49% | Pass |
| `rich512-r02` | `[72211, 72212]` | `[72213, 72214]` | 39.08% | 53.50% | 40.82% | 56.50% | 5.49% | Pass |
| `stack512-short-r01` | `[72121, 72122]` | `[72123, 72124]` | 43.09% | 64.50% | 38.78% | 62.50% | 6.59% | Pass |
| `stack512-short-r02` | `[72221, 72222]` | `[72223, 72224]` | 44.87% | 60.50% | 44.90% | 67.50% | 6.59% | Pass |

### Arm summaries vs W52 `w2-split2-t50` (`50.19%`)

| Arm | n | Metric | Mean | W52 Δ (pp) | Paired item 95% CI (pp) | Soup SD (pp) | Python Math <55% |
|---|---:|---|---:|---:|---|---:|---|
| `stacked` | 2 | Overall | 42.45% | −7.74 | [−10.71, −4.81] | 1.62 | Pass (0/2) |
| `stacked` | 2 | Arithmetic | 59.00% | −23.75 | [−29.75, −17.75] | 9.19 | — |
| `stacked` | 2 | GSM8K Easy | 41.50% | −1.70 | [−8.84, +5.10] | 0.96 | — |
| `stacked` | 2 | Python Math | 60.50% | −8.25 | [−13.75, −2.75] | 2.12 | — |
| `stacked` | 2 | MBPP Easy | 8.79% | +2.75 | [−2.20, +7.69] | 1.55 | — |
| `rich512` | 2 | Overall | 42.57% | −7.61 | [−10.49, −4.76] | 4.94 | Pass (0/2) |
| `rich512` | 2 | Arithmetic | 63.75% | −19.00 | [−25.25, −12.50] | 14.50 | — |
| `rich512` | 2 | GSM8K Easy | 39.80% | −3.40 | [−9.52, +2.38] | 1.44 | — |
| `rich512` | 2 | Python Math | 61.25% | −7.50 | [−13.25, −1.75] | 6.72 | — |
| `rich512` | 2 | MBPP Easy | 5.49% | −0.55 | [−4.95, +3.85] | 0.00 | — |
| `stack512-short` | 2 | Overall | 43.98% | −6.20 | [−8.83, −3.55] | 1.26 | Pass (0/2) |
| `stack512-short` | 2 | Arithmetic | 62.50% | −20.25 | [−26.50, −14.00] | 2.83 | — |
| `stack512-short` | 2 | GSM8K Easy | 41.84% | −1.36 | [−7.48, +4.76] | 4.33 | — |
| `stack512-short` | 2 | Python Math | 65.00% | −3.75 | [−8.50, +1.25] | 3.54 | — |
| `stack512-short` | 2 | MBPP Easy | 6.59% | +0.55 | [−3.30, +3.85] | 0.00 | — |

## Extension gate (`>= 50.0%`)

Dependent gate `5268457` (`afterok:5268456`) evaluated all three two-soup screen means:
- **`stacked`:** `42.45%` (`648929/1528800`) — **SCREENED OUT**
- **`rich512`:** `42.57%` (`4339/10192`) — **SCREENED OUT**
- **`stack512-short`:** `43.98%` (`44827/101920`) — **SCREENED OUT**

## Exact checkpoint ledger

- Base `s123` (4,737 updates): `2,830,116,177,932,451,840` FLOPs
- Single branch (708 parent + 50 tail = 758 updates at 98,304 pos/update): `2,915,028,625,006,264,320` FLOPs
- `split2-t50` soup (2 × 758 = 1,516 updates): **`2,999,941,072,080,076,800` FLOPs** (`<= 3e18` strict cap, exact integer sum)

## Kuma provenance, SHA-256 receipts, and reproduction

- **Scratch root:** `/scratch/bche/cs433-soup-parent-recipe-9796ab9`
- **Screen array:** `5268456_[0-5%6]` (all 6 tasks `COMPLETED`, `0:0`, `00:38:38`–`00:43:24` each)
- **Dependent gate:** `5268457` (`COMPLETED`, `0:0`, `00:00:06`)
- **Archive hard-links (`/scratch/bche/results/checkpoints/sft/soup-parent-recipe/`):**
  - `aea6b3b5426f358a611cce7e97c2e44e4304509a9f01d3f639174094a99313fd` `stacked-r01/model_000000.pt`
  - `d377b9c12aeb2a56209475c7dbe538c53686527a7fe596f301c79f7d3976b286` `stacked-r01/meta_000000.json`
  - `f02d2cbdbc63b9b52f75756d4b6d0a35ca2073287f9191ce677cc2ad9225ea5b` `stacked-r02/model_000000.pt`
  - `5839f80831da5ecff446afadb6ae920ea64930e9649f46e89b5e64a297d13cba` `stacked-r02/meta_000000.json`
  - `51ae561c89d1793fc791cfe756bb7f9982e6ac53ef41b4d0afc219f2db2832f4` `rich512-r01/model_000000.pt`
  - `eb60283b91414b77c78c782ea1243e5b512d764bc5bb4e8c899b9858140e484a` `rich512-r01/meta_000000.json`
  - `afcbbbcde91abf4dd97cbe0d79c51b814ab987977eb967456022b6538adc2cc3` `rich512-r02/model_000000.pt`
  - `3cb5e7a442762770f5b237a168284a3d9bcbbd703bbe0937777d32d3ca7ee387` `rich512-r02/meta_000000.json`
  - `fac1fa7aa7befd414d082b52b400b038ce32283ffc1694ac909132e555b0bb36` `stack512-short-r01/model_000000.pt`
  - `71736d3051bbde080e3f23fd146261b662eb6f523fcdc3b7faf482b4d6b44333` `stack512-short-r01/meta_000000.json`
  - `4c34143e133bda9c04e11aa1ceb4144267c043b8d3fd6389b40ab36f95d2de20` `stack512-short-r02/model_000000.pt`
  - `a6e1fe8519a93e18876f898922e54113ffedad256f8b40b63255d34639d5c6ff` `stack512-short-r02/meta_000000.json`

Reproduce report collection on Kuma:

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-parent-recipe-9796ab9/runner/collect.sh'
```
