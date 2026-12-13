# W65: Shifting ~10M RL tokens into SFT (`520+25` split2 soup + 30M code RL)

**Verdict: NOT BETTER than W53 under the pre-registered decision rule (FAIL on Criterion 1 and Criterion 2; PASS on Criterion 3).** Shifting 126 SFT updates from code RL into the `stack512` parents (`457 -> 520` updates, horizon `716 -> 815`, code RL `40M/39M -> 30M`) raised the matched pre-RL soup control by **+2.66 pp** (`44.29% -> 46.94%`, item 95% CI `[+0.90, +4.44]`, all 3 pairs improved), and `30M` code RL still lifted the `520+25` soup by **+3.44 pp** (`46.94% -> 50.38%`, item 95% CI `[+1.63, +5.25]`), but the combined endpoint fell short of the paired W53 replicates (`r01, r02, r04`):
- **Pre-registered Criterion 1 (`3-pair mean >= paired W53 + 1.00 pp`):** **FAIL** — W65 **`50.38%`** vs paired W53 **`51.74%`**, Δ **`-1.36 pp`** (item-bootstrap 95% CI **`[-3.15, +0.41]`**).
- **Pre-registered Criterion 2 (`>= 2 of 3 pairs improve`):** **FAIL** — **`1/3`** pairs improved (`r01: 50.35% vs 52.82% (-2.48 pp)`, `r02: 49.91% vs 53.10% (-3.19 pp)`, `r04: 50.89% vs 49.30% (+1.59 pp)`).
- **Pre-registered Criterion 3 (`no subset drops significantly`, 95% item CI upper bound `< 0` vs W53):** **PASS** — none of the 4 subsets dropped significantly (`Arithmetic -1.33 pp [-4.33, +1.67]`, `GSM8K Easy -2.27 pp [-6.80, +2.27]`, `Python Math -0.00 pp [-3.67, +3.67]`, `MBPP Easy -1.83 pp [-4.76, +0.73]`).
- **Seed spread (reported separately from item-bootstrap CIs):** W65 `rl-soup-520` had much tighter replicate spread than W53 on these 3 seed pairs (SD **0.49 pp**, range `49.91%–50.89%` vs W53 SD **2.12 pp**, range `49.30%–53.10%`).
- **Mechanism:** With 10M fewer code RL tokens (`30M` vs `40M/39M`), Arithmetic calculator invocation was nearly identical (`92.3%` vs `93.3%`), while uncalled accuracy was higher (`30.4%` vs `15.0%`), negative-subtraction accuracy remained lower than W53 (`36.1%` vs `55.6%`), and GSM8K Easy / MBPP Easy finished `2.27 pp` / `1.83 pp` lower.
- **Strict `<= 3e18` ledger compliance:** All 12 saved W65 RL checkpoints (`steps 200, 400, 600` and terminal `618/624/621`) stayed strictly `<= 3e18` (`99.917%–99.923%`), and only the final checkpoint was scored.

## Design and strict compute ledger (`scripts.plan_budget`)

- **Model (`d14`):** `estimate_flops()` = **1,139,543,640** FLOPs/token; `W2 d14:4737` base = **2,830,116,177,932,451,840** FLOPs (`94.34%` of `3e18`).
- **SFT allocation:** Each lineage uses a **520-update** `stack512` parent (`512 × 192 = 98,304` positions/update, proportional LR horizon `round(2220 × 520 / 1416) = 815`, `init_lr_frac 0.8`) + **25-update** tail (`192 × 512`, `horizon 150`, `init_lr_frac 0.4`, fresh optimizer), strictly deterministic via the W42 adapter, then uniformly averaged in FP64. Total SFT across both lineages = `1,090` updates (`122,103,650,805,350,400` FLOPs; `+126` updates = `+14.115e15` FLOPs vs W53's `964` updates).
- **Pre-RL soup control (`no-rl-control-r0{1,2,4}`):** **2,952,219,828,737,802,240** FLOPs (`98.407%` of `3e18`), leaving **47,780,171,262,197,760** FLOPs below `3e18`.
- **Pre-submission `30,000,000` code-RL ledger verification:**
  - At W53 measured rate (`1.508e9` FLOPs/token): `45,240,000,000,000,000` FLOPs (`1.508%` of `B`).
  - At `1.508e9` + `2.5%` margin: `46,371,000,000,000,000` FLOPs -> **`2,998,590,828,737,802,240`** total FLOPs (`1.409e15` headroom below `3e18`).
  - Official `scripts.plan_budget` (`1.35 × 1,139,543,640 = 1,538,383,914` FLOPs/tok): `46,151,517,420,000,000` FLOPs -> `2,998,371,346,157,802,240` (`99.95%`, `OK, within budget`); even `+2.5%` on `plan_budget` stays `<= 3e18` (`2,999,525,134,093,302,240`).
- **Paired seeds:** Exact match to W53 `r01` `(53101, 53102)`, `r02` `(53201, 53202)`, `r04` `(53401, 53402)`.

## Per-replicate final scores and exact ledgers

| Study & Arm | Rep | Seeds | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Code RL tok | Total FLOPs | FLOPs/RL tok |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W53 no-rl-control (457+25) | 1 | 53101,53102 | 48.34% | 84.50% | 36.05% | 64.00% | 8.79% | 0 | 2,938,105,094,791,495,680 | — |
| W53 soup-then-rl-code | 1 | 53101,53102 | 52.82% | 96.00% | 44.90% | 66.00% | 4.40% | 40,034,524 | 2,998,460,350,112,751,616 | 1,507,580,191 |
| W65 no-rl-control (520+25) | 1 | 53101,53102 | 50.39% | 81.00% | 42.86% | 70.00% | 7.69% | 0 | 2,952,219,828,737,802,240 | — |
| W65 rl-soup-520 (30M code) | 1 | 53101,53102 | 50.35% | 89.50% | 41.50% | 66.00% | 4.40% | 30,026,874 | 2,997,537,843,457,543,168 | 1,509,248,506 |
| W53 no-rl-control (457+25) | 2 | 53201,53202 | 39.20% | 46.00% | 40.82% | 64.50% | 5.49% | 0 | 2,938,105,094,791,495,680 | — |
| W53 soup-then-rl-code | 2 | 53201,53202 | 53.10% | 84.00% | 44.22% | 71.00% | 13.19% | 40,014,516 | 2,998,445,168,526,137,856 | 1,507,954,607 |
| W65 no-rl-control (520+25) | 2 | 53201,53202 | 42.25% | 60.00% | 37.41% | 65.00% | 6.59% | 0 | 2,952,219,828,737,802,240 | — |
| W65 rl-soup-520 (30M code) | 2 | 53201,53202 | 49.91% | 78.50% | 42.86% | 69.50% | 8.79% | 30,019,694 | 2,997,693,745,180,414,976 | 1,514,802,797 |
| W53 no-rl-control (457+25) | 4 | 53401,53402 | 45.32% | 66.00% | 38.78% | 71.00% | 5.49% | 0 | 2,938,105,094,791,495,680 | — |
| W53 soup-then-rl-code | 4 | 53401,53402 | 49.30% | 73.50% | 44.90% | 70.00% | 8.79% | 39,044,624 | 2,997,062,212,072,134,656 | 1,509,993,214 |
| W65 no-rl-control (520+25) | 4 | 53401,53402 | 48.18% | 69.00% | 43.54% | 72.50% | 7.69% | 0 | 2,952,219,828,737,802,240 | — |
| W65 rl-soup-520 (30M code) | 4 | 53401,53402 | 50.89% | 81.50% | 42.86% | 71.50% | 7.69% | 30,002,001 | 2,997,521,140,270,573,568 | 1,509,943,005 |

## Paired per-replicate deltas (`r01, r02, r04`)

| Rep | W53 ctrl | W65 ctrl | Δ ctrl (`520−457`) | W53 code RL | W65 code RL | Δ W65−W53 (RL) | Pair improved? |
|---:|---:|---:|---:|---:|---:|---:|---|
| `r01` | 48.34% | 50.39% | +2.05 pp | 52.82% | 50.35% | **-2.48 pp** | NO |
| `r02` | 39.20% | 42.25% | +3.05 pp | 53.10% | 49.91% | **-3.19 pp** | NO |
| `r04` | 45.32% | 48.18% | +2.86 pp | 49.30% | 50.89% | **+1.59 pp** | YES |

## Paired item-bootstrap 95% CIs (20,000 stratified resamples)

| Metric | W65 `rl-soup-520` | W65 `no-rl-control` | Δ vs W65 ctrl (item 95% CI) | Paired W53 `code-rl` | Δ vs W53 (item 95% CI) |
|---|---:|---:|---|---:|---|
| Overall | **50.38%** | 46.94% | **+3.44 pp** `[+1.63, +5.25]` | **51.74%** | **-1.36 pp** `[-3.15, +0.41]` |
| Arithmetic | 83.17% | 70.00% | +13.17 pp `[+9.67, +16.67]` | 84.50% | -1.33 pp `[-4.33, +1.67]` |
| GSM8K Easy | 42.40% | 41.27% | +1.13 pp `[-3.40, +5.67]` | 44.67% | -2.27 pp `[-6.80, +2.27]` |
| Python Math | 69.00% | 69.17% | -0.17 pp `[-3.83, +3.50]` | 69.00% | -0.00 pp `[-3.67, +3.67]` |
| MBPP Easy | 6.96% | 7.33% | -0.37 pp `[-2.93, +1.83]` | 8.79% | -1.83 pp `[-4.76, +0.73]` |

Matched no-RL control shift (`520+25` vs `457+25`, overall): `46.94%` vs `44.29%` (**+2.66 pp**, item 95% CI `[+0.90, +4.44]`).

## Seed spread across replicates (`n = 3`, `r01, r02, r04`)

| Arm | Metric | Mean | Sample SD (pp) | Min | Max |
|---|---|---:|---:|---:|---:|
| W65 `rl-soup-520` | Overall | **50.38%** | **0.49** | 49.91% | 50.89% |
| W65 `rl-soup-520` | Arithmetic | 83.17% | 5.69 | 78.50% | 89.50% |
| W65 `rl-soup-520` | GSM8K Easy | 42.40% | 0.79 | 41.50% | 42.86% |
| W65 `rl-soup-520` | Python Math | 69.00% | 2.78 | 66.00% | 71.50% |
| W65 `rl-soup-520` | MBPP Easy | 6.96% | 2.29 | 4.40% | 8.79% |
| W65 `no-rl-control` | Overall | 46.94% | 4.21 | 42.25% | 50.39% |
| W53 paired `soup-then-rl-code` | Overall | **51.74%** | **2.12** | 49.30% | 53.10% |
| W53 paired `no-rl-control` | Overall | 44.29% | 4.65 | 39.20% | 48.34% |

## Mid-run `3e18` cap audit across all saved W65 RL checkpoints

All 12 saved checkpoints across `r01, r02, r04` (`steps 200, 400, 600, final`) stayed strictly `<= 3e18`:

| Replicate | Step | Code tokens | `C_RL` (FLOPs) | Total FLOPs | % of `3e18` | <= `3e18` |
|---|---:|---:|---:|---:|---:|---|
| `r01` | 200 | 9,803,951 | 14,939,711,869,040,536 | 2,967,159,540,606,842,880 | 98.905% | OK |
| `r01` | 400 | 19,499,313 | 29,540,341,720,148,928 | 2,981,760,170,457,951,232 | 99.392% | OK |
| `r01` | 600 | 29,143,277 | 43,994,254,116,068,096 | 2,996,214,082,853,870,592 | 99.874% | OK |
| `r01` | 618 (final) | 30,026,874 | 45,318,014,719,740,864 | 2,997,537,843,457,543,168 | 99.918% | OK |
| `r02` | 200 | 9,738,439 | 14,938,383,266,676,376 | 2,967,158,212,004,478,464 | 98.905% | OK |
| `r02` | 400 | 19,301,337 | 29,375,101,812,157,248 | 2,981,594,930,549,959,680 | 99.386% | OK |
| `r02` | 600 | 28,836,553 | 43,698,757,235,550,976 | 2,995,918,585,973,353,472 | 99.864% | OK |
| `r02` | 624 (final) | 30,019,694 | 45,473,916,442,612,616 | 2,997,693,745,180,414,976 | 99.923% | OK |
| `r04` | 200 | 9,782,207 | 14,958,266,620,544,152 | 2,967,178,095,358,346,240 | 98.906% | OK |
| `r04` | 400 | 19,402,933 | 29,423,666,704,035,520 | 2,981,643,495,441,837,568 | 99.388% | OK |
| `r04` | 600 | 28,976,986 | 43,767,521,929,755,136 | 2,995,987,350,667,557,376 | 99.866% | OK |
| `r04` | 621 (final) | 30,002,001 | 45,301,311,532,771,432 | 2,997,521,140,270,573,568 | 99.917% | OK |

## Arithmetic calculator call behaviour (`r01, r02, r04`; 200 items/rep, 24 neg-sub items/rep)

| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W53 `no-rl-control` (457+25) | 3 | 65.50% | 405/600 (67.5%) | 478 | 478 | 91.6% | 11.3% | 34/72 | 23.6% |
| W53 `soup-then-rl-code` | 3 | 84.50% | 560/600 (93.3%) | 614 | 614 | 89.5% | 15.0% | 67/72 | 55.6% |
| W65 `no-rl-control` (520+25) | 3 | 70.00% | 441/600 (73.5%) | 501 | 501 | 90.0% | 14.5% | 36/72 | 20.8% |
| W65 `rl-soup-520` (30M code) | 3 | 83.17% | 554/600 (92.3%) | 625 | 625 | 87.5% | 30.4% | 59/72 | 36.1% |

## Kuma provenance & reproduction

- **Scratch root:** `/scratch/bche/cs433-rl-soup-520-w65`
- **Hard-linked weights archive (`SHA256SUMS` verified):** `/scratch/bche/results/checkpoints/rl/rl-soup-520/{no-rl-control-r0{1,2,4},rl-soup-520-r0{1,2,4}}/`

| Job | Stage | Options | State | Elapsed | Nodes |
|---|---|---|---|---|---|
| `5287345_[0-5]` | `w65-sft` | `--gres=gpu:1 --array=0-5%3 --nice=100` | COMPLETED (`0:0`) | `00:15:16`–`00:17:11` | `kl001, kl007, kl014, kl018` |
| `5287346_[0-2]` | `w65-ctrl` | `--gres=gpu:1 --array=0-2%3 --nice=100 --dependency=afterok:5287345` | COMPLETED (`0:0`) | `00:00:54`–`00:01:03` | `kl001, kl011, kl014` |
| `5287347_[0-2]` | `w65-rl` | `--gres=gpu:1 --array=0-2%3 --nice=100 --dependency=afterok:5287346` | COMPLETED (`0:0`) | `01:46:35`–`02:17:52` | `kl001, kl011, kl018` |

```bash
ssh kuma 'source /scratch/bche/cs433-rl-soup-520-w65/runner/setup.sh && "$python" "$runner/study.py" "$root" collect'
```
