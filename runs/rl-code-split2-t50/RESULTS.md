# W56 prospective 40M code-only RL on split2-t50

**Verdict (2026-12-12): Code RL strongly outperforms its shortened control (+7.24 pp), yet loses overall vs the full-SFT 52.49% submission (-4.91 pp).** Across 3 disjoint `split2-t50` soups (`P = 431` parents, `50`-update tails), 40M fixed-dose code-only RL recovered **+7.24 pp** (`47.58%` vs `40.34%`, paired item 95% CI `[+5.17, +9.33]`, seed 95% CI `[-1.69, +16.18]`), driven by Arithmetic (`54.50% -> 72.83%`, `+18.33 pp`) and Python Math (`65.00% -> 72.00%`, `+7.00 pp`). However, cutting `554` parent SFT updates (`708 -> 431`) to fund `40M` code RL degraded the `no-rl-control` soup by **−12.16 pp** vs the `52.49%` (`52.4935%`) full-SFT submission (`40.34% vs 52.49%`, item CI `[-14.97, -9.33]`), so `code-rl` (`47.58%`) still finished **−4.91 pp** below `52.49%` (`[-7.68, -2.10]`; and **−6.90 pp** `45.60% vs 52.49%` on the matched `52131–52134` seed block `r01`). All 6 runs completed `0:0` strictly under `3e18` FLOPs (`2,997.77e15–2,997.97e15`, ~`2.0e15` FLOPs headroom).

## Design

W55 (`runs/rl-cut/`) found a post-hoc inverted-U peak on `cut10` code-only RL at `20pct` (`~39.2M` tokens, `+3.40 pp` vs matched `cut10` control). W56 runs a prospective, fixed-dose test of **40M code-only RL tokens** on top of the actual submission recipe (`split2-t50`, current deterministic runner `runs/experiment-split2-t50.sh` whose full-SFT `r01` submission scored **52.4935%**).

- **Shortened parents & proportional LR horizon (`scripts.plan_budget` + safety margin):** Keep both `50`-update tails (`192` positions, batch `512`, `horizon 150`, `init_lr_frac 0.4`, `warmdown_ratio 0.5`, `gsm8k:16,mbpp:8,tinygsm:0.125`) and shorten both `stack512` parents identically from `708` to **431 updates** (`433` fits under `3e18` at `1.35x` with only `1.355e14` planned headroom, whereas `431` removes two extra updates per parent to guarantee `>= 4e14` planned headroom — `5.84e14` FLOPs — so token/step-boundary variance like W53's `1.5e14` overshoot cannot breach `3e18`; `P = 434` would cost `3,000,088,538,143,441,920` FLOPs > `3e18`). Scale the parent LR horizon proportionally from W34 `2,220 / 1,416` (equivalently `1,110 / 708`): `round(2220 × 431 / 1416) = 676`.
- **Two arms across 3 disjoint soups (`r01`, `r02`, `r03`):**
  1. `no-rl-control`: Shortened `split2-t50` soup (`431`-update parents + `50`-update tails, uniformly averaged in FP64 via `runs/weight-averaging/export_split2.py`), evaluated via unchanged official `scripts.evaluate` (`w5-capture.py`).
  2. `code-rl`: Starting from `no-rl-control-r0{1,2,3}`, run stock `scripts.chat_rl --source sft --math-tokens 0 --code-tokens 40000000 --save-every 200` using frozen `prepare_data --rl` splits (`tinygsm`, `mbpp`). **Fixed prospective dose:** evaluate ONLY the final RL checkpoint (`max(step)`), with zero intermediate checkpoint selection.
- **Seed blocks:** Replicate 1 (`r01`) reuses the submitted `split2-t50` seeds `(52131, 52133)` and `(52132, 52134)`. Replicates 2 and 3 use two fresh disjoint 4-seed blocks verified unused across W41b/W51/W52/W52b/W53: `r02`: `(56101, 56103), (56102, 56104)` and `r03`: `(56201, 56203), (56202, 56204)`.
- **Coordination with W53 (`runs/rl-soup/`):** W53 tests `40M` RL on `split2-t25` (`457`-update parents, `25`-update tails) in its separate scratch root `/scratch/bche/cs433-rl-soup-0d48585-w53`; W56 does not touch W53's scratch or archive and uses its own scratch root `/scratch/bche/cs433-rl-code-split2-t50-w56` with the current `experiment-split2-t50.sh` runner (`runs/sft-redesign/adapter.py deterministic` + `runs/submission-best/train_parent.py` + `scripts/chat_sft.py`).

## Strict compute ledgers (`<= 3e18` exact)

| Stage / Arm | Pretraining FLOPs | SFT updates (removed) | SFT FLOPs | Planned RL FLOPs (`1.35x`, 40M code) | Planned Total FLOPs | Headroom vs `3e18` |
|---|---:|---:|---:|---:|---:|---:|
| `submission-t50` (`r01`, 52.4935%) | 2,830,116,177,932,451,840 | 1,516 (0) | 169,824,894,147,624,960 | 0 | 2,999,941,072,080,076,800 | 58,927,919,923,200 |
| `no-rl-control` (`P=431, T=50`) | 2,830,116,177,932,451,840 | 962 (554) | 107,764,873,463,070,720 | 0 | 2,937,881,051,395,522,560 | 62,118,948,604,477,440 |
| `code-rl` (`P=431, T=50, +40M code`) | 2,830,116,177,932,451,840 | 962 (554) | 107,764,873,463,070,720 | 61,535,356,560,000,000 | 2,999,416,407,955,522,560 | 583,592,044,477,440 |

## Provenance and Kuma jobs

- **Scratch root:** `/scratch/bche/cs433-rl-code-split2-t50-w56`
- **Checkpoint archive:** `/scratch/bche/results/checkpoints/rl/rl-code-split2-t50/` (hard-linked weights + `ingredients.json` + `SHA256SUMS`)
- **Frozen inputs:**
  - W2 base: `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14/model_004737.pt` (`sha256: bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`)
  - `52.49%` submission reference: `/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/{evaluation.json,predictions.jsonl}` (**52.4935%**, Arithmetic `88.50%`, GSM8K `45.58%`, PyMath `71.50%`, MBPP `4.40%`)
  - RL problem splits: `/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl`

| Stage | Job ID | Scope | Array / Dependency | Walltime | State at submission |
|---|---|---|---|---:|---|
| `sft` (cancelled) | `5278543` | Initial `P=433` dispatch (cancelled before starting to add margin) | `0-5%6` | 00:45:00 | CANCELLED before start |
| `ctrl` / `rl` (cancelled) | `5278544`, `5278545` | Initial `P=433` dependent stages | `afterok:5278543` | — | CANCELLED before start |
| `sft` | `5278898` (`_0..5`) | 6 shortened strict SFT branches (`r01–r03`, `431` parent + `50` tail) | `0-5%6` | 14m15s–15m33s / 00:45:00 | `COMPLETED 0:0` (`kl001`, `kl012`) |
| `ctrl` | `5278899` (`_0..2`) | 3 FP64 control soups (`no-rl-control-r01..r03`) + official eval + archive | `0-2%6`, `afterok:5278898` | 51s–1m31s / 00:15:00 | `COMPLETED 0:0` (`kl001`) |
| `rl` | `5278900` (`_0..2`) | 3 code-only 40M RL runs (`code-rl-r01..r03`) + final-only official eval + archive | `0-2%6`, `afterok:5278899` | 2h21m–3h49m / 04:00:00 | `COMPLETED 0:0` (`kl017`, `kl013`) |

## Per-replicate scores and exact ledgers (`<= 3e18`)

All 3 RL runs stayed ~`2.0e15–2.2e15` FLOPs below the strict `3,000,000,000,000,000,000` cap (measured code RL cost `1.497e9–1.501e9` FLOPs/tok, below `scripts.plan_budget`'s `1.538e9` estimate).

| Arm | Rep | Branches (p/t seeds) | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Code RL tok | RL FLOPs | Total FLOPs | FLOPs/RL tok |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `submission-t50` | `r01` | `52131/52133, 52132/52134` | **52.49%** | 88.50% | 45.58% | 71.50% | 4.40% | 0 | 0 | 2,999,941,072,080,076,800 | — |
| `no-rl-control` | `r01` | `52131/52133, 52132/52134` | 39.20% | 52.50% | 38.10% | 64.00% | 2.20% | 0 | 0 | 2,937,881,051,395,522,560 | — |
| `no-rl-control` | `r02` | `56101/56103, 56102/56104` | 37.92% | 46.00% | 38.78% | 62.50% | 4.40% | 0 | 0 | 2,937,881,051,395,522,560 | — |
| `no-rl-control` | `r03` | `56201/56203, 56202/56204` | 43.89% | 65.00% | 38.78% | 68.50% | 3.30% | 0 | 0 | 2,937,881,051,395,522,560 | — |
| `code-rl` | `r01` | `52131/52133, 52132/52134` | 45.60% | 61.50% | 38.10% | 74.00% | 8.79% | 40,043,721 | 60,088,994,544,149,848 | 2,997,970,045,939,672,576 | 1,500,584,687 |
| `code-rl` | `r02` | `56101/56103, 56102/56104` | 49.11% | 83.50% | 40.14% | 69.50% | 3.30% | 40,009,987 | 59,889,230,074,414,488 | 2,997,770,281,469,937,152 | 1,496,857,024 |
| `code-rl` | `r03` | `56201/56203, 56202/56204` | 48.04% | 73.50% | 42.86% | 72.50% | 3.30% | 40,015,442 | 59,956,981,135,242,720 | 2,997,838,032,530,765,312 | 1,498,346,092 |

## Paired comparisons

### `code-rl` vs matched `no-rl-control` (`n = 3` soups)

| Metric | `code-rl` | `no-rl-control` | Δ (pp) | Paired item 95% CI (pp) | Seed 95% CI (df=2, pp) |
|---|---:|---:|---:|---|---|
| Overall | **47.58%** | 40.34% | **+7.24** | [+5.17, +9.33] | [-1.69, +16.18] |
| Arithmetic | 72.83% | 54.50% | +18.33 | [+13.67, +23.00] | [-22.91, +59.57] |
| GSM8K Easy | 40.36% | 38.55% | +1.81 | [-2.95, +6.58] | [-3.35, +6.98] |
| Python Math | 72.00% | 65.00% | +7.00 | [+2.83, +11.33] | [-0.45, +14.45] |
| MBPP Easy | 5.13% | 3.30% | +1.83 | [-0.73, +4.76] | [-8.50, +12.17] |

### `code-rl` (`n = 3` soups) vs `52.49%` submission

| Metric | `code-rl` (3 soups) | `52.49%` sub | Δ (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---|
| Overall | 47.58% | **52.49%** | **-4.91** | [-7.68, -2.10] |
| Arithmetic | 72.83% | 88.50% | -15.67 | [-21.00, -10.17] |
| GSM8K Easy | 40.36% | 45.58% | -5.22 | [-12.24, +1.81] |
| Python Math | 72.00% | 71.50% | +0.50 | [-4.83, +6.00] |
| MBPP Easy | 5.13% | 4.40% | +0.73 | [-3.30, +4.40] |

### `no-rl-control` (`n = 3` soups) vs `52.49%` submission

| Metric | `ctrl` (3 soups) | `52.49%` sub | Δ (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---|
| Overall | 40.34% | **52.49%** | **-12.16** | [-14.97, -9.33] |
| Arithmetic | 54.50% | 88.50% | -34.00 | [-39.67, -28.17] |
| GSM8K Easy | 38.55% | 45.58% | -7.03 | [-14.06, -0.00] |
| Python Math | 65.00% | 71.50% | -6.50 | [-11.50, -1.33] |
| MBPP Easy | 3.30% | 4.40% | -1.10 | [-5.86, +2.93] |

### Matched submitted seeds `r01` (`52131–52134`): `code-rl r01` vs `52.49%` submission

| Metric | `code-rl r01` | `52.49%` sub | Δ (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---|
| Overall | 45.60% | **52.49%** | **-6.90** | [-10.47, -3.32] |
| Arithmetic | 61.50% | 88.50% | -27.00 | [-35.00, -19.00] |
| GSM8K Easy | 38.10% | 45.58% | -7.48 | [-15.65, +0.68] |
| Python Math | 74.00% | 71.50% | +2.50 | [-4.50, +9.50] |
| MBPP Easy | 8.79% | 4.40% | +4.40 | [+0.00, +9.89] |

## Arithmetic calculator call behaviour

`200` items per replicate (`600` total; `24` negative-subtraction items/rep verified as `72` total across 3 reps):

| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no-rl-control` | 3 | 54.50% | 383/600 (63.8%) | 479 | 478 | 78.6% | 12.0% | 30/72 | 13.9% |
| `code-rl` | 3 | 72.83% | 550/600 (91.7%) | 679 | 678 | 76.9% | 28.0% | 61/72 | 48.6% |

40M code-only RL boosted calculator invocation from **63.8%** (`383/600`) to **91.7%** (`550/600`) and lifted negative-subtraction accuracy from **13.9%** to **48.6%**, driving the `+18.33 pp` Arithmetic recovery (`+7.00 pp` on Python Math too). Yet the shortened `P = 431` SFT parent with a `50`-update tail started so far below full `split2-t50` (`40.34% vs 52.49%`, Arithmetic calculator call rate collapsed to `63.8%`) that `40M` code RL could not close the SFT deficit.

## Archived checkpoints (`/scratch/bche/results/checkpoints/rl/rl-code-split2-t50/`)

All 6 scored checkpoint directories verified `sha256sum -c SHA256SUMS` (`OK`) as hard links:

| Archive directory | Checkpoint file | Model SHA-256 | Meta SHA-256 |
|---|---|---|---|
| `no-rl-control-r01` | `model_000000.pt` | `db8ea6a4b8bf602728ca4486fe8b64c8c3c7a2f77107a05a3cf24ea667e5f8cb` | `a7ce2f5a8ab07daec3719e9d043796209e870ae6902ba8a1c205e50a897d5fc4` |
| `no-rl-control-r02` | `model_000000.pt` | `39380993df7fcf2219d80b2af49c73ea7b52e25e40988231a13b7a644b4dfb8f` | `6e2cfb0f121824bc356ba48f8483592556064d954a9b72157d093185c21c0166` |
| `no-rl-control-r03` | `model_000000.pt` | `7daac119c6b2f863639aeba8c0c7293d5511bbfb4fdcf557873d32aeae18ee59` | `c021c74253192fd34bcbe4408014a3fe1e8a493ca0fc29c9aa2d8f6397682cd6` |
| `code-rl-r01` | `model_000830.pt` | `b94d4e09b5fcad288ea3d89648704cda9915fbb17738221366957bbd9d660877` | `d7927b74ef86dd6432e10198c1040627d679c6461431e1e1814420f1c9db379e` |
| `code-rl-r02` | `model_000825.pt` | `7d8edc2c4b7d46ff25cd1385a009ce221bb6b4f663a24ee44ef5739dcd55bb9d` | `e6a1e1dbbb10146a184cda361526d0a21f3224ebd1ea7f15dc0c4c3464852b54` |
| `code-rl-r03` | `model_000833.pt` | `7a45db3307bf0c9483456b78d338a05ea82810bcbc38a16e692e8b9f065123ac` | `efcd3e1e5a6e2350750b67ab7454e58a9f80b1ab0f49c1b502c1812e0be79585` |

## Reproduction and collection

```bash
ssh kuma 'bash /scratch/bche/cs433-rl-code-split2-t50-w56/runner/collect.sh'
```
