# W57 tail hyperparameters under the soup regime

**Verdict: the default 25-update tail (`horizon=150`, `init_lr_frac=0.4`) remains best under same-parent souping; all five alternative tail recipes fell below the matched W50 `tails3` control (48.01%) on parents `s1`, `s2`, `s42` and were screened out by the dependent gate.** Across the five arms (`lr-high` 47.54%, `lr-low` 47.36%, `warmdown` 47.26%, `short5` 47.20%, `long2` 46.02%), overall deltas ranged from **−0.48 pp to −1.99 pp**. In `long2` (2 × 50 updates), averaging improved `+0.59` pp over a single 50-update tail (`45.43%`), but remained **−1.99 pp** behind `tails3` with both paired item (`[-3.62, -0.40]`) and paired seed (`[-2.68, -1.30]`) 95% CIs below zero. No soup scored below 55% on Python Math (`64.00%–76.50%`).

## Screening panel (parents `s1`, `s2`, `s42`)

Matched W50 `tails3` control (3 × 25 updates at `horizon=150`, `init_lr_frac=0.4`, read-only from W50): **48.01%** (seed 95% CI `[42.93%, 53.09%]`, SD `2.04` pp; Arithmetic `74.17%`, GSM8K Easy `42.86%`, Python Math `71.00%`, MBPP Easy `4.03%`; per-seed `46.36, 47.38, 50.30`).

| Arm | Tail recipe | Overall | Seed 95% CI | SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Per-seed overall (%) | Δ vs `tails3` (pp) | Paired item 95% CI | Paired seed 95% CI | Single `tail0` mean | Soup − single (pp) | PM < 55% |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|
| control (`tails3`) | 3 × 25 @ h150, lr0.4 | **48.01%** | [42.93%, 53.09%] | 2.04 | 74.17% | 42.86% | 71.00% | 4.03% | 46.36, 47.38, 50.30 | — | — | — | — | — | 0/3 |
| `lr-high` | 3 × 25 @ h150, lr0.8 | 47.54% | [39.41%, 55.66%] | 3.27 | 74.83% | 40.82% | 69.00% | 5.49% | 48.04, 44.04, 50.53 | −0.48 | [−2.09, +1.12] | [−6.89, +5.94] | 45.19% | +2.35 | 0/3 |
| `lr-low` | 3 × 25 @ h150, lr0.2 | 47.36% | [44.54%, 50.18%] | 1.13 | 75.00% | 41.04% | 69.00% | 4.40% | 47.85, 46.06, 48.17 | −0.65 | [−2.02, +0.71] | [−5.37, +4.07] | 46.77% | +0.59 | 0/3 |
| `warmdown` | 3 × 25 @ h25, lr0.4 | 47.26% | [43.86%, 50.66%] | 1.37 | 73.50% | 41.50% | 70.00% | 4.03% | 46.24, 46.71, 48.81 | −0.76 | [−2.01, +0.50] | [−2.47, +0.96] | 46.35% | +0.91 | 0/3 |
| `short5` | 5 × 15 @ h90, lr0.4 | 47.20% | [46.31%, 48.08%] | 0.36 | 75.33% | 41.72% | 67.33% | 4.40% | 47.52, 46.81, 47.26 | −0.82 | [−2.25, +0.63] | [−6.06, +4.43] | 46.76% | +0.44 | 0/3 |
| `long2` | 2 × 50 @ h150, lr0.4 | 46.02% | [41.55%, 50.50%] | 1.80 | 72.50% | 40.59% | 67.33% | 3.66% | 44.46, 45.61, 47.99 | −1.99 | [−3.62, −0.40] | [−2.68, −1.30] | 45.43% | +0.59 | 0/3 |

### Interpretation

- **Higher tail LR (`lr-high`, 0.8):** Doubled the soup gain over a single tail (`+2.35` pp over `45.19%`, vs `+0.44` to `+0.91` pp for the other arms), confirming that larger step sizes create more ingredient diversity for averaging to exploit—and nudged `lr-high-s42` to `50.53%` and MBPP Easy to `5.49%` (`+1.47` pp). However, single-tail quality dropped too far (`45.19%`) and seed dispersion widened (`SD 3.27` pp, `s2` at `44.04%`), leaving the mean `−0.48` pp below `tails3`.
- **Lower LR (`lr-low`, 0.2), shorter tails (`short5`, 5 × 15), and in-tail warmdown (`warmdown`, h25):** All three reduced cross-parent variance (`SD 0.36` to `1.37` pp vs `2.04` pp for `tails3`), with `short5` achieving a remarkably tight `0.36` pp SD across parents and `75.33%` Arithmetic. However, all three sacrificed GSM8K Easy (`−1.13` to `−1.81` pp) and Python Math (`−1.00` to `−3.67` pp) and gained less from averaging (`+0.44` to `+0.91` pp over `tail0`).
- **Longer tails (`long2`, 2 × 50):** Averaging did not rescue 50-update tails (`46.02%`, `−1.99` pp vs `tails3`, item CI `[−3.62, −0.40]`, seed CI `[−2.68, −1.30]`). Both single 50-update tails (`45.43%`) and their 2-way soup underperformed 25-update tails across every subset.

## Dependent gate decisions

Gate rule: extend an arm to parents `s3`, `s4`, `s5` if its 3-parent screen mean beats matched `tails3` (48.01%) by `>= +0.5 pp`, OR improves a weak subset (`math/gsm8k_easy` or `code/mbpp_easy`, where control `< 55%`) by `>= +3.0 pp` without losing overall (`>= 0.0 pp`).

| Arm | Screen overall | Control | Δ overall (pp) | GSM8K Easy Δ (pp) | MBPP Easy Δ (pp) | Gate outcome | PM < 55% |
|---|---:|---:|---:|---:|---:|---|---|
| `lr-high` | 47.54% | 48.01% | −0.48 | −2.04 | +1.47 | SCREENED OUT | none |
| `lr-low` | 47.36% | 48.01% | −0.65 | −1.81 | +0.37 | SCREENED OUT | none |
| `short5` | 47.20% | 48.01% | −0.82 | −1.13 | +0.37 | SCREENED OUT | none |
| `long2` | 46.02% | 48.01% | −1.99 | −2.27 | −0.37 | SCREENED OUT | none |
| `warmdown` | 47.26% | 48.01% | −0.76 | −1.36 | +0.00 | SCREENED OUT | none |

All five arms were screened out (`extend.skipped = none`); no `s3`/`s4`/`s5` jobs were launched.

## Per-soup official scores

| Soup | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Single `tail0` overall | Python Math < 55% |
|---|---:|---:|---:|---:|---:|---:|---|
| `lr-high-s1` | 48.04% | 74.50% | 39.46% | 70.50% | 7.69% | 45.37% | ok |
| `lr-high-s2` | 44.04% | 68.50% | 38.78% | 64.50% | 4.40% | 42.14% | ok |
| `lr-high-s42` | 50.53% | 81.50% | 44.22% | 72.00% | 4.40% | 48.04% | ok |
| `lr-low-s1` | 47.85% | 74.50% | 44.90% | 66.50% | 5.49% | 47.09% | ok |
| `lr-low-s2` | 46.06% | 72.50% | 36.05% | 73.50% | 2.20% | 44.98% | ok |
| `lr-low-s42` | 48.17% | 78.00% | 42.18% | 67.00% | 5.49% | 48.24% | ok |
| `short5-s1` | 47.52% | 74.00% | 45.58% | 65.00% | 5.49% | 47.57% | ok |
| `short5-s2` | 46.81% | 72.00% | 39.46% | 72.50% | 3.30% | 46.78% | ok |
| `short5-s42` | 47.26% | 80.00% | 40.14% | 64.50% | 4.40% | 45.92% | ok |
| `long2-s1` | 44.46% | 69.50% | 39.46% | 64.50% | 4.40% | 43.02% | ok |
| `long2-s2` | 45.61% | 71.00% | 40.14% | 68.00% | 3.30% | 45.31% | ok |
| `long2-s42` | 47.99% | 77.00% | 42.18% | 69.50% | 3.30% | 47.96% | ok |
| `warmdown-s1` | 46.24% | 71.00% | 45.58% | 64.00% | 4.40% | 44.85% | ok |
| `warmdown-s2` | 46.71% | 71.00% | 36.05% | 76.50% | 3.30% | 45.88% | ok |
| `warmdown-s42` | 48.81% | 78.50% | 42.86% | 69.50% | 4.40% | 48.32% | ok |

## Design and exact compute ledgers

All arms start from the frozen `s123` base (`d14-check/d14-20-40-40-s123`, step 4,737, SHA-256 `42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d`) and frozen `stack512-short` parents (1,416 updates on 1,416 horizon, 512 positions, batch 192, microbatch 12, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, `init_lr_frac=0.8`) reused read-only from W38 (`s1`, `s2`, `s42`). Every new tail uses the strict deterministic W27/W38 adapter (`order-trainer.py`, seeds `s + 1000 * offset` for `offset = 0..k-1`, 192 positions, microbatch 32, batch 512, `gsm8k:16,mbpp:8,tinygsm:0.125`, fresh optimizer, embedding LR 0.3, unembedding LR 0.008, matrix LR 0.02, warmup 0.0, warmdown 0.5, final LR frac 0.0), float64 uniform weight averaging (`w41_soup.py`), and the official 638-item evaluator (`w5-capture.py`).

- Base `s123` (step 4,737): `2,830,116,177,932,451,840` FLOPs
- Parent `stack512-short` (1,416 updates): `158,622,724,348,968,960` FLOPs (cumulative `2,988,738,902,281,420,800` FLOPs)
- Rate per SFT update (98,304 positions): `112,021,697,986,560` FLOPs
- `lr-high` (75 tail updates: 3 × 25 @ h150, lr 0.8): soup = `2,997,140,529,630,412,800` FLOPs; single `tail0` = `2,991,539,444,731,084,800` FLOPs
- `lr-low` (75 tail updates: 3 × 25 @ h150, lr 0.2): soup = `2,997,140,529,630,412,800` FLOPs; single `tail0` = `2,991,539,444,731,084,800` FLOPs
- `short5` (75 tail updates: 5 × 15 @ h90, lr 0.4): soup = `2,997,140,529,630,412,800` FLOPs; single `tail0` = `2,990,419,227,751,219,200` FLOPs
- `long2` (100 tail updates: 2 × 50 @ h150, lr 0.4): soup = `2,999,941,072,080,076,800` FLOPs; single `tail0` = `2,994,339,987,180,748,800` FLOPs
- `warmdown` (75 tail updates: 3 × 25 @ h25, lr 0.4): soup = `2,997,140,529,630,412,800` FLOPs; single `tail0` = `2,991,539,444,731,084,800` FLOPs

All checkpoints strictly satisfy `<= 3,000,000,000,000,000,000` FLOPs without tolerance.

## Kuma provenance and SHA-256 archive

- Scratch root: `/scratch/bche/cs433-soup-tail-hparams-3cd6f2e-w57`
- Scored soup archive (hard-linked with `ingredients.json` and `SHA256SUMS`): `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/`
- `5267117_[0-14%6]` (`w57-screen`): all 15 screen tasks completed `0:0` in `00:05:28` to `00:08:10`.
- `5267118` (`w57-gate`): failed (`1:0`) due to a `KeyError` in `run_gate`; fixed in `study.py`, `source.sha256` refreshed without altering `plan.json` or any checkpoints, and `submit.sh gate` + `collect.sh` executed cleanly to write `gate.json`, `extend.skipped`, and `results.md`.

### Published SHA-256 receipts

- `0fed4ec8803081a303810308bd8dd4f703595ec17e54b8501605e9aa42e88f6d` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/lr-high-s1/model_000000.pt`
- `2c8e8c69622b1004efb9ca88b3e41465e7f00d8049caa56fba11e905d4696dbd` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/lr-high-s2/model_000000.pt`
- `775a6d137151894844382641dec01a596083f65da9f7bcc1a06d64e48ae01bc0` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/lr-high-s42/model_000000.pt`
- `0cc9dbe804a07b526751bba6bb66f357dc69460df8068ead4be4b3075b31f864` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/lr-low-s1/model_000000.pt`
- `73213e4a9a71c87117ad7080383ab8f12150b2eb39b7c1ce40c28e4ff972a595` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/lr-low-s2/model_000000.pt`
- `d462898c7d4a7f88b110c2cd3e5470f901cdc4571a5794d99eb84c43c1e71044` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/lr-low-s42/model_000000.pt`
- `c3c4f85ec6ecbaaba475b9d23639342a20f96c55d03f442e80c6e23e72e3fb9b` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/short5-s1/model_000000.pt`
- `396cc4893f22ec90c0d8fbe4acae82d7fa8330e51e1d66dbd00f6b32dfc55c61` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/short5-s2/model_000000.pt`
- `47fc9ee3ab49ca65dba33fb7297001ee2e9b714f9bccf46800e5b222f61ecf44` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/short5-s42/model_000000.pt`
- `40da51b70d3d86c05a1a62eb24d2d20939afd39aee70bd68cb3031ba5d9ded36` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/long2-s1/model_000000.pt`
- `d25abe5ddb093f8b7ca34e5c288e2da8c2d80eb56acce0a516405201b87dee16` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/long2-s2/model_000000.pt`
- `8ff504aa9db0a4c56c1fa96d9a8a6104106640869401b31582d161aab6996137` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/long2-s42/model_000000.pt`
- `31b7f56898cc5f4893a86e4a121f7b3a4e7a6b6496910515be53f8d78f370ca3` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/warmdown-s1/model_000000.pt`
- `642985a486d00b3b338419e25a79628b4e4f0cd65f7b6899366041883c635eb3` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/warmdown-s2/model_000000.pt`
- `185d5fef0c02daab24dc3a5066ed2e44ca29e0f3c6bad1487a5a926512a5a713` `/scratch/bche/results/checkpoints/sft/soup-tail-hparams/warmdown-s42/model_000000.pt`

### Reproduction

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-tail-hparams-3cd6f2e-w57/runner/collect.sh'
```
