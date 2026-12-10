# W51 split2 transfer and parent recipe comparisons

**Primary endpoint is the uniform two-lineage soup at tail 25.** The fixed comparator is the three-replicate W41b split2 mean of **47.76%** with **0.97 pp** soup SD. Each W51 recipe uses two branches per soup and three disjoint seed pairs. W51 scores each tail individually before averaging. [W41b](../w41b/RESULTS.md)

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

| Job | Work | First verified state, December 10 at 13:55 CET |
|---|---|---|
| `5264029_[0-23%6]` | Strict SFT and 24 official ingredient evaluations | Pending on priority |
| `5264030_[0-11%6]` | Build, score and publish 12 soups | Pending on successful completion of `5264029` |

CPU preflight verified the frozen base, trainer, evaluator and Magicoder inputs and reproduced W41b's 47.76% mean from the three official per-item receipts. The live queue gave no projected start at the first check.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-6a85a28-w51/runner/collect.sh'
```
