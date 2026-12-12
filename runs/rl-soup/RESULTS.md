# W53 RL on top of the split2 soup

**Verdict.** **`soup-then-rl-code`** (40M/39M code-only RL on top of the shortened `split2` soup) is the clear winner across all tested placements and mixtures, beating both the matched no-RL shortened soup and the full-SFT W41b `split2` baseline (`47.76%`):
- **Six-soup extension panel (`r01, r02, r04, r05, r06, r07`, `n = 6`):** **51.72%** overall (SD **1.65 pp**) vs matched `no-rl-control` **45.01%** (SD **3.31 pp**, paired Δ **+6.71 pp**, item 95% CI **[+5.32, +8.09]**) and vs W41b `split2` **47.76%** (**+3.97 pp**, item 95% CI **[+1.99, +5.95]**).
- **All 7 completed `soup-then-rl-code` replicates (`r01`–`r07`, incl. gated `r03`, `n = 7`):** **51.43%** overall (SD **1.69 pp**) vs matched `no-rl-control` **44.55%** (SD **3.26 pp**, paired Δ **+6.88 pp**, item 95% CI **[+5.54, +8.21]**) and vs W41b `split2` **47.76%** (**+3.67 pp**, item 95% CI **[+1.70, +5.65]**).
- **Packaged submission (`soup-then-rl-code-r02`, `53.10%`):** Verified via `scripts.evaluate --submission` (job `5279073`) at **53.10%** (`OK, within budget`, **2,998,445,168,526,137,856** FLOPs measured, `scripts.check_flops` passed). Note `r05` (`53.42%`) landed later during the extension rerun. Evidence in [../submission-rl-code/README.md](../submission-rl-code/README.md).
- **Other arms (`r01`–`r03`):** `no-rl-control` (`n = 7`) **44.55% ± 3.26 pp** (`-3.20 pp` vs W41b); `soup-then-rl-math` (`n = 2`, screened out) **44.37% ± 5.10 pp** (`+0.60 pp` vs control, `-3.39 pp` vs W41b); `soup-then-rl-mix` (`n = 3`) **44.96% ± 3.10 pp** (`+1.85 pp` vs control, `-2.79 pp` vs W41b); `rl-then-soup` (`n = 3`) **45.81% ± 2.95 pp** (`+2.69 pp` vs control, `-1.95 pp` vs W41b).
- **Mechanism:** Code-only RL on the soup lifts Arithmetic calculator invocation from **69.1%** (`967/1,400`, `no-rl-control`) to **92.6%** (`1,297/1,400`) and doubles negative-result subtraction accuracy (**26.8% → 54.8%**), lifting Arithmetic accuracy from **67.71% → 84.86%** (`+17.14 pp` across `n = 7`), while also improving GSM8K Easy (`+5.73 pp`), Python Math (`+3.07 pp`), and MBPP Easy (`+1.57 pp`) over the matched shortened soup.
- **Mid-run strict `3e18` cap check:** Every saved checkpoint across all 7 completed `soup-then-rl-code` runs (`steps 200, 400, 600, 800, final`; 35 checkpoints total) remained strictly `<= 3e18`.

## Design and RL budget (`scripts.plan_budget`)

- **Model (`d14`):** `estimate_flops()` = **1,139,543,640** FLOPs per training position.
- **Frozen W2 base (`d14:4737`):** `2,483,552,256` tokens = **2,830,116,177,932,451,840** FLOPs (`94.34%` of `B = 3e18`).
- **SFT cost:** Each update (`512 × 192 = 98,304` positions) costs **112,021,697,986,560** FLOPs.
- **RL cost (`scripts.plan_budget`, `rl.COST_PER_TOKEN = 1.35`):** **1,538,383,914** FLOPs per RL token.
- **SFT funding:** Both `stack512` parents are shortened from `733` to **457 updates** (proportional LR horizon `round(2220 × 457 / 1416) = 716`), while preserving both `25`-update tails (`192` positions, batch `512`, `horizon 150`, `init_lr_frac 0.4`, fresh optimizer). Across the two lineages this removes **552 SFT updates** (`276` per parent; `1,516 → 964` updates = `61,835,977,288,581,120` FLOPs freed; pre-RL shortened `split2` soup = **2,938,105,094,791,495,680** FLOPs).
- **RL budgets:** `40M` tokens (`2.05%` of `B`, `61.535e15` planned FLOPs) for `soup-then-rl-code` (`r01`–`r03`) and `soup-then-rl-mix` (`r01`–`r03`); **`39M` tokens** (`2.5%` RL safety margin, `59.997e15` planned FLOPs) for `soup-then-rl-math` (`r01`–`r02`), `rl-then-soup` (`2 × (9.75M + 9.75M)`, `r01`–`r03`), and the 4-replicate `soup-then-rl-code` extension (`r04`–`r07`), after the initial 40M `soup-then-rl-math` and `rl-then-soup` screen runs (`5274586_0,3,4,7`) measured `~1.547e9–1.552e9` FLOPs/token and overshot `3e18` by `3.4e13–1.5e14` FLOPs.
- **Disjoint SFT seeds:** `r01` `(53101, 53102)`, `r02` `(53201, 53202)`, `r03` `(53301, 53302)` (gated), `r04` `(53401, 53402)`, `r05` `(53501, 53502)`, `r06` `(53601, 53602)`, `r07` `(53701, 53702)`.

## Per-replicate scores and exact ledgers

| Arm | Rep | Stage | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Math RL tok | Code RL tok | Total FLOPs | FLOPs/RL tok |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W41b split2 | 1 | final | 48.88% | 71.50% | 44.22% | 71.00% | 8.79% | 0 | 0 | 2,999,941,072,080,076,800 | — |
| W41b split2 | 2 | final | 47.28% | 66.50% | 44.22% | 68.50% | 9.89% | 0 | 0 | 2,999,941,072,080,076,800 | — |
| W41b split2 | 3 | final | 47.11% | 71.50% | 42.86% | 67.50% | 6.59% | 0 | 0 | 2,999,941,072,080,076,800 | — |
| no-rl-control | 1 | final | 48.34% | 84.50% | 36.05% | 64.00% | 8.79% | 0 | 0 | 2,938,105,094,791,495,680 | — |
| no-rl-control | 2 | final | 39.20% | 46.00% | 40.82% | 64.50% | 5.49% | 0 | 0 | 2,938,105,094,791,495,680 | — |
| no-rl-control | 3 | final | 41.79% | 59.50% | 38.78% | 64.50% | 4.40% | 0 | 0 | 2,938,105,094,791,495,680 | — |
| no-rl-control | 4 | final | 45.32% | 66.00% | 38.78% | 71.00% | 5.49% | 0 | 0 | 2,938,105,094,791,495,680 | — |
| no-rl-control | 5 | final | 47.32% | 74.00% | 38.10% | 69.50% | 7.69% | 0 | 0 | 2,938,105,094,791,495,680 | — |
| no-rl-control | 6 | final | 46.45% | 81.00% | 37.41% | 63.00% | 4.40% | 0 | 0 | 2,938,105,094,791,495,680 | — |
| no-rl-control | 7 | final | 43.43% | 63.00% | 40.14% | 64.00% | 6.59% | 0 | 0 | 2,938,105,094,791,495,680 | — |
| soup-then-rl-math | 1 | final | 47.97% | 83.00% | 44.90% | 58.50% | 5.49% | 39,030,831 | 0 | 2,998,492,457,609,962,496 | 1,547,170,820 |
| soup-then-rl-math | 1 | mid (~20M) | 48.94% | 79.50% | 49.66% | 60.00% | 6.59% | — | — | 2,966,553,917,558,026,240 | — |
| soup-then-rl-math | 2 | final | 40.76% | 53.00% | 42.86% | 59.50% | 7.69% | 39,016,412 | 0 | 2,998,648,591,914,206,208 | 1,551,744,356 |
| soup-then-rl-math | 2 | mid (~20M) | 37.12% | 40.00% | 44.90% | 57.00% | 6.59% | — | — | 2,966,493,871,784,379,904 | — |
| soup-then-rl-math | 3 | final | Screened out | — | — | — | — | — | — | — | — |
| soup-then-rl-code | 1 | final | 52.82% | 96.00% | 44.90% | 66.00% | 4.40% | 0 | 40,034,524 | 2,998,460,350,112,751,616 | 1,507,580,191 |
| soup-then-rl-code | 1 | mid (~20M) | 50.03% | 92.50% | 40.82% | 63.50% | 3.30% | — | — | 2,967,384,013,038,902,784 | — |
| soup-then-rl-code | 2 | final | 53.10% | 84.00% | 44.22% | 71.00% | 13.19% | 0 | 40,014,516 | 2,998,445,168,526,137,856 | 1,507,954,607 |
| soup-then-rl-code | 2 | mid (~20M) | 50.23% | 80.00% | 43.54% | 67.50% | 9.89% | — | — | 2,967,222,295,880,947,712 | — |
| soup-then-rl-code | 3 | final | 49.68% | 85.00% | 40.14% | 67.00% | 6.59% | 0 | 40,034,073 | 2,998,653,647,804,123,648 | 1,512,425,503 |
| soup-then-rl-code | 3 | mid (~20M) | 49.24% | 81.50% | 42.18% | 64.50% | 8.79% | — | — | 2,967,638,115,890,333,696 | — |
| soup-then-rl-code | 4 | final | 49.30% | 73.50% | 44.90% | 70.00% | 8.79% | 0 | 39,044,624 | 2,997,062,212,072,134,656 | 1,509,993,214 |
| soup-then-rl-code | 4 | mid (~20M) | 49.67% | 76.00% | 44.90% | 69.00% | 8.79% | — | — | 2,967,428,341,395,064,320 | — |
| soup-then-rl-code | 5 | final | 53.42% | 90.00% | 42.18% | 76.00% | 5.49% | 0 | 39,023,892 | 2,997,082,016,706,603,008 | 1,511,302,920 |
| soup-then-rl-code | 6 | final | 51.15% | 89.00% | 44.90% | 63.00% | 7.69% | 0 | 39,008,303 | 2,996,935,470,074,127,872 | 1,508,150,080 |
| soup-then-rl-code | 6 | mid (~20M) | 50.10% | 89.00% | 41.50% | 60.00% | 9.89% | — | — | 2,967,603,801,523,055,104 | — |
| soup-then-rl-code | 7 | final | 50.54% | 76.50% | 48.98% | 69.00% | 7.69% | 0 | 39,016,493 | 2,997,037,692,344,970,752 | 1,510,453,478 |
| soup-then-rl-code | 7 | mid (~20M) | 50.17% | 77.50% | 48.98% | 66.50% | 7.69% | — | — | 2,967,385,844,924,898,304 | — |
| soup-then-rl-mix | 1 | final | 48.11% | 80.00% | 43.54% | 64.50% | 4.40% | 20,033,696 | 20,042,762 | 2,999,572,403,679,884,800 | 1,533,751,034 |
| soup-then-rl-mix | 1 | mid (~20M) | 46.64% | 72.00% | 46.26% | 65.00% | 3.30% | — | — | 2,967,045,364,586,647,040 | — |
| soup-then-rl-mix | 2 | final | 41.90% | 54.50% | 40.82% | 63.50% | 8.79% | 20,034,684 | 20,019,486 | 2,999,610,401,926,749,696 | 1,535,553,156 |
| soup-then-rl-mix | 2 | mid (~20M) | 41.19% | 54.50% | 39.46% | 62.00% | 8.79% | — | — | 2,966,895,149,706,443,264 | — |
| soup-then-rl-mix | 3 | final | 44.87% | 62.00% | 44.90% | 66.00% | 6.59% | 20,008,918 | 20,037,222 | 2,999,537,233,910,745,600 | 1,534,033,970 |
| soup-then-rl-mix | 3 | mid (~20M) | 42.12% | 58.00% | 41.50% | 63.50% | 5.49% | — | — | 2,967,146,470,452,868,096 | — |
| rl-then-soup | 1 | final | 49.21% | 84.50% | 40.14% | 64.50% | 7.69% | 19,523,793 | 19,588,460 | 2,998,677,992,306,077,696 | 1,548,693,641 |
| rl-then-soup | 1 | mid (~20M) | 49.52% | 86.00% | 41.50% | 64.00% | 6.59% | — | — | 2,968,157,884,744,226,304 | — |
| rl-then-soup | 2 | final | 44.22% | 60.50% | 45.58% | 62.00% | 8.79% | 19,524,693 | 19,567,309 | 2,998,585,111,198,912,512 | 1,547,119,956 |
| rl-then-soup | 2 | mid (~20M) | 43.05% | 57.50% | 44.90% | 61.00% | 8.79% | — | — | 2,967,940,902,068,571,648 | — |
| rl-then-soup | 3 | final | 43.99% | 70.00% | 42.18% | 55.00% | 8.79% | 19,575,582 | 19,581,935 | 2,998,591,487,540,593,664 | 1,544,694,286 |
| rl-then-soup | 3 | mid (~20M) | 44.98% | 70.50% | 44.22% | 57.50% | 7.69% | — | — | 2,967,859,884,693,693,440 | — |

## Paired arm comparisons (terminal checkpoints)

Paired item 95% intervals use 20,000 stratified bootstrap resamples with equal subset weight across the 638 validation items. `SD` is sample SD across replicates.

| Arm | Reps | Metric | Arm mean | Arm SD (pp) | Control mean | Δ vs ctrl (pp) | Ctrl item 95% CI | W41b mean | Δ vs W41b (pp) | W41b item 95% CI |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `no-rl-control` | 1–7 (`n=7`) | Overall | 44.55% | 3.26 | — | — | — | 47.76% | -3.20 | [-5.08, -1.31] |
| `soup-then-rl-math` | 1,2 (`n=2`) | Overall | 44.37% | 5.10 | 43.77% | +0.60 | [-1.50, +2.75] | 47.76% | -3.39 | [-5.84, -0.90] |
| `soup-then-rl-code` (6-soup ext panel) | 1,2,4,5,6,7 (`n=6`) | Overall | **51.72%** | 1.65 | 45.01% | **+6.71** | [+5.32, +8.09] | 47.76% | **+3.97** | [+1.99, +5.95] |
| `soup-then-rl-code` (all 7 reps) | 1–7 (`n=7`) | Overall | **51.43%** | 1.69 | 44.55% | **+6.88** | [+5.54, +8.21] | 47.76% | **+3.67** | [+1.70, +5.65] |
| `soup-then-rl-code` (all 7 reps) | 1–7 (`n=7`) | Arithmetic | 84.86% | 7.82 | 67.71% | +17.14 | [+14.57, +19.79] | 69.83% | +15.02 | [+11.26, +18.86] |
| `soup-then-rl-code` (all 7 reps) | 1–7 (`n=7`) | GSM8K Easy | 44.31% | 2.73 | 38.58% | +5.73 | [+2.72, +8.75] | 43.76% | +0.55 | [-4.08, +5.12] |
| `soup-then-rl-code` (all 7 reps) | 1–7 (`n=7`) | Python Math | 68.86% | 4.14 | 65.79% | +3.07 | [+0.43, +5.79] | 69.00% | -0.14 | [-4.29, +4.02] |
| `soup-then-rl-code` (all 7 reps) | 1–7 (`n=7`) | MBPP Easy | 7.69% | 2.84 | 6.12% | +1.57 | [-0.78, +4.08] | 8.42% | -0.73 | [-3.92, +2.35] |
| `soup-then-rl-mix` | 1–3 (`n=3`) | Overall | 44.96% | 3.10 | 43.11% | +1.85 | [-0.08, +3.81] | 47.76% | -2.79 | [-5.22, -0.40] |
| `rl-then-soup` | 1–3 (`n=3`) | Overall | 45.81% | 2.95 | 43.11% | +2.69 | [+1.12, +4.28] | 47.76% | -1.95 | [-4.17, +0.27] |

## Arithmetic calculator call behaviour

| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no-rl-control` | 7 | 67.71% | 967/1,400 (69.1%) | 1,115 | 1,115 | 91.4% | 14.8% | 81/168 | 26.8% |
| `soup-then-rl-math` | 2 | 68.00% | 289/400 (72.2%) | 322 | 322 | 87.2% | 18.0% | 31/48 | 16.7% |
| `soup-then-rl-code` | 7 | 84.86% | 1,297/1,400 (92.6%) | 1,546 | 1,546 | 89.4% | 28.2% | 143/168 | 54.8% |
| `soup-then-rl-mix` | 3 | 65.50% | 404/600 (67.3%) | 449 | 449 | 87.1% | 20.9% | 41/72 | 15.3% |
| `rl-then-soup` | 3 | 71.67% | 427/600 (71.2%) | 455 | 455 | 91.8% | 22.0% | 43/72 | 30.6% |

## Mid-run `3e18` cap audit (`soup-then-rl-code`)

All 35 saved checkpoints across `r01`–`r07` (`steps 200, 400, 600, 800, final`) stayed strictly `<= 3e18`:
- `r01`: `98.432% → 98.913% → 99.389% → 99.864% → 99.949%` (`2,998,460,350,112,751,616`)
- `r02`: `98.428% → 98.907% → 99.380% → 99.852% → 99.948%` (`2,998,445,168,526,137,856`)
- `r03`: `98.438% → 98.921% → 99.401% → 99.877% → 99.955%` (`2,998,653,647,804,123,648`)
- `r04`: `98.434% → 98.914% → 99.390% → 99.866% → 99.902%` (`2,997,062,212,072,134,656`)
- `r05`: `98.438% → 98.922% → 99.401% → 99.879% → 99.903%` (`2,997,082,016,706,603,008`)
- `r06`: `98.434% → 98.920% → 99.399% → 99.876% → 99.898%` (`2,996,935,470,074,127,872`)
- `r07`: `98.432% → 98.913% → 99.388% → 99.863% → 99.901%` (`2,997,037,692,344,970,752`)

## Kuma provenance

- **Scratch root:** `/scratch/bche/cs433-rl-soup-0d48585-w53`
- **Hard-linked weights archive:** `/scratch/bche/results/checkpoints/rl/rl-soup/<arm>-r0{1..7}/` (with `ingredients.json` and `SHA256SUMS`)
- **Packaged submission:** `/scratch/bche/results/submission/w53-rl-code-r02` (job `5279073` COMPLETED in `37s`, evidence in [../submission-rl-code/](../submission-rl-code/))

| Job | Stage | Scope | State |
|---|---|---|---|
| `5264670_[0-3]` | `sft-screen` | 4 strict shortened SFT branches (`r01`, `r02`) | COMPLETED (`0:0`) |
| `5264672_1`, `5274585_1` | `ctrl-screen` | `no-rl-control-r0{1,2}` | COMPLETED (`0:0`) |
| `5274586_[1,2,5,6]`, `5278912_[0,3,4,7]` | `rl-screen` | All 8 screen RL runs (`r01`, `r02`) | COMPLETED (`0:0`) |
| `5278913` | `gate` | `soup-then-rl-math` screened out; `code`, `mix`, `rl-then-soup` passed | COMPLETED (`0:0`) |
| `5283931`, `5283932`, `5283933_[9,10,11]` | `r03` (gated) | `r03` SFT, `no-rl-control-r03`, and passing RL arms | COMPLETED (`0:0`) |
| `5279029`, `5279030` | `ext-sft`, `ext-ctrl` | `r04`–`r07` SFT branches and `no-rl-control-r0{4..7}` | COMPLETED (`0:0`) |
| `5279031_[0,2,3]` | `ext-rl` | `soup-then-rl-code-r0{4,6,7}` (`39M` code RL) | COMPLETED (`0:0`; `5279031_1` `TIMEOUT` at `3:30:18`) |
| `5284382_1` | `ext-rl-r05` | `soup-then-rl-code-r05` (`39M` code RL, `6h` limit, final only) | COMPLETED (`0:0`, `02:16:21` on `kl011`) |
| `5279073` | `w53-pkg-eval` | Official `scripts.evaluate --submission` (`53.10%`) | COMPLETED (`0:0`) |

```bash
ssh kuma 'source /scratch/bche/cs433-rl-soup-0d48585-w53/runner/setup.sh && "$python" "$runner/collect_all.py" "$root"'
```
