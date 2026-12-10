# W51 split2 transfer and parent recipe comparisons

**The initial seed-123 split2 gain did not replicate.** Across six soups, s123 split2 scored **46.87%** at tail 25 versus **47.76%** for W41b split2, a change of **−0.89 pp** with paired item 95% CI **[−3.10, +1.33] pp**. Soup SD was **5.21 pp** versus **0.97 pp** for W41b. Arithmetic improved by **12.08 pp**, while Python Math fell by **13.75 pp**. W41b remains the best recipe by the tested overall means. [W41b](../w41b/RESULTS.md)

## W51 official tail-25 results

Each row uses three disjoint seed pairs. The ingredient mean averages six separately scored tail-25 checkpoints. All intervals compare the soup's overall accuracy to the same W41b split2 item receipts.

| Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Ingredient mean | Soup SD (pp) | Δ vs W41b (pp) | Item 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| W41b split2 reference | 47.76% | 69.83% | 43.76% | 69.00% | 8.42% | — | 0.97 | — | — |
| s123 split2, initial three | 50.04% | 85.17% | 41.95% | 63.50% | 9.52% | 44.05% | 1.79 | +2.28 | [−0.10, +4.65] |
| s123 short | 46.16% | 72.00% | 40.36% | 63.83% | 8.42% | 42.03% | 5.76 | −1.60 | [−4.06, +0.86] |
| W2 short | 44.82% | 55.50% | 44.67% | 74.33% | 4.76% | 40.01% | 0.89 | −2.94 | [−5.15, −0.72] |
| s123 Magicoder | 46.18% | 70.17% | 41.95% | 60.50% | 12.09% | 40.06% | 1.51 | −1.58 | [−4.10, +0.89] |

All four original arms scored above their own separately evaluated ingredient means. W2 short improved Python Math by 5.33 pp versus W41b, with a paired item interval of [+1.50, +9.17] pp, while Arithmetic fell by 14.33 pp. The Magicoder arm improved MBPP Easy by 3.66 pp, with an interval of [−0.37, +8.06] pp.

## Pre-registered design

| Arm | Frozen base | Parent | Parent updates / LR horizon | Exact soup FLOPs |
|---|---|---|---:|---:|
| s123 split2 transfer | W13 d14 20/40/40 seed 123 | W41b split2 stack512 | 733 / 1,149 | 2,999,941,072,080,076,800 |
| s123 short | W13 d14 20/40/40 seed 123 | W38 stack512-short | 733 / 733 | 2,999,941,072,080,076,800 |
| W2 short | W2 d14 seed 42 | W38 stack512-short | 733 / 733 | 2,999,941,072,080,076,800 |
| s123 Magicoder | W13 d14 20/40/40 seed 123 | W44 low, stack512-short with `magicoder:5` | 733 / 733 | 2,999,941,072,080,076,800 |

The transfer arm follows the explicit base-only swap of W41b's recipe. Its parent is W41b's 512-position whole-row stack512, with horizon 1,149. The short variants scale W38's 1,416 horizon by 733/1,416 to 733. All parents use 512 positions, batch 192, microbatch 12, LR fraction 0.8, packed conversation isolation and `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The W44 treatment uses the frozen catalog's Magicoder complete rows. Every parent and tail starts with a fresh optimizer and strict W27 deterministic training. The tail follows the unchanged W41b 192-position settings, stops at 25, and keeps the 150-update horizon.

Seed pairs are (5101, 5102), (5201, 5202), and (5301, 5302). The same new pairs are used across arms to match the data-order seeds. Compared with W41b, the seeds and trained SFT branches are independent. The pre-registered comparison subtracts W41b's mean correctness from each arm's mean correctness by official item ID. It uses 20,000 bootstrap resamples stratified across Arithmetic, GSM8K Easy, Python Math and MBPP Easy, with equal subset weight. Report overall and subset means, sample SD across three soups, and the per-arm and per-replicate ingredient performance. The item intervals condition on the tested seeds and bases.

Both bases cost 2,830,116,177,932,451,840 FLOPs. The union counts the base once and charges two independent 733-update parents plus two 25-update tails. The result is exactly 1,516 SFT updates at 112,021,697,986,560 FLOPs each, with 58,927,919,923,200 FLOPs of headroom. An individual ingredient totals 2,915,028,625,006,264,320 FLOPs.

Two 50-update tails under the same ceiling require 708-update parents and use all 1,516 available SFT updates. Preserving proportional schedules requires fresh parent horizons of 1,110 for the transfer arm and 708 for the short arms. This option requires 24 additional nearly full-cost parent branches and is outside the cheap extension.

## Kuma and collection

Scratch root `/scratch/bche/cs433-weight-averaging-6a85a28-w51`. Candidate checkpoints and metadata are published by hard link under `/scratch/bche/results/checkpoints/sft/weight-averaging/w51-<arm>-r<replicate>/` with `ingredients.json` and `SHA256SUMS`.

| Job | Work | Final Slurm status |
|---|---|---|
| `5264029_[0-23%6]` | Strict SFT and 24 official ingredient evaluations | 24 completed, all `0:0` |
| `5264030_[0-11%6]` | Build, score and publish 12 soups | 12 completed, all `0:0` |

CPU preflight verified the frozen base, trainer, evaluator and Magicoder inputs and reproduced W41b's 47.76% mean from the three official per-item receipts. Final collection verified the official scoring receipts and budget. All 15 W51 and W51b published soups passed SHA-256 checks for the weights, metadata, and ingredient record. The published weight and metadata files shared inodes with their scratch sources.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-6a85a28-w51/runner/collect.sh'
```

## W51b confirmation

W51b fixed the original s123 split2 recipe and added three disjoint seed pairs. Each soup kept 733 parent updates, the 1,149-update horizon, tail 25, and **2,999,941,072,080,076,800 FLOPs**. The same strict runner evaluated all six ingredients and published soups r04–r06 in the original checkpoint archive.

| Panel | Overall | Soup SD (pp) | Overall Δ (pp) | Item 95% CI (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Initial three | 50.04% | 1.79 | +2.28 | [−0.10, +4.65] | 85.17% | 41.95% | 63.50% | 9.52% |
| Confirmation three | 43.70% | 5.87 | −4.05 | [−6.55, −1.60] | 78.67% | 42.18% | 47.00% | 6.96% |
| All six | **46.87%** | **5.21** | **−0.89** | **[−3.10, +1.33]** | **81.92%** | **42.06%** | **55.25%** | **8.24%** |

| Replicate | Seeds | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---|---:|---:|---:|---:|---:|
| r01 | 5101 / 5102 | 48.05% | 75.00% | 40.82% | 66.50% | 9.89% |
| r02 | 5201 / 5202 | 50.52% | 89.50% | 44.90% | 60.00% | 7.69% |
| r03 | 5301 / 5302 | 51.53% | 91.00% | 40.14% | 64.00% | 10.99% |
| r04 | 5401 / 5402 | 45.85% | 73.00% | 44.22% | 58.50% | 7.69% |
| r05 | 5501 / 5502 | 37.06% | 80.50% | 40.14% | 21.00% | 6.59% |
| r06 | 5601 / 5602 | 48.19% | 82.50% | 42.18% | 61.50% | 6.59% |

The six-soup Python Math change was **−13.75 pp** versus W41b, with paired item 95% CI **[−18.67, −8.83] pp**. Every s123 soup scored below the W41b Python Math mean of 69.00%. Replicate r05 was the weakest at **21.00%**, down from **70.00% and 61.50%** for its two separately scored ingredients. That replicate's Python Math drop appeared after averaging. The six-soup Arithmetic change was **+12.08 pp** with interval **[+7.83, +16.33] pp**.

| Job | Work | Final Slurm status |
|---|---|---|
| `5267768_[0-5%6]` | Six strict branches and official ingredient evaluations | Six completed, all `0:0` |
| `5267769_[0-2%6]` | Three confirmation soups, dependent on `5267768` | Three completed, all `0:0` |

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-6a85a28-w51b/runner/confirm.sh collect'
```
