# SFT schedule on the full-budget FineWeb base

**lower-lr** had the highest final seed mean, **28.82%**, across seeds 1, 2 and 42. The highest individual score was **32.83%** for **lower-lr**, seed 2, step 1742. Each score uses all 638 official validation items with equal weight for the four subsets.

**extra** had the lowest average within-seed variance over the saved checkpoints in the final quarter, **1.80 pp²**. The highest-mean recipe had **10.27 pp²**. The highest-scoring checkpoint is `/scratch/bche/cs433-sft-schedule-9796ab9/nanochat/chatsft_checkpoints/lower-lr-s2/model_001742.pt`.

| Recipe | Matched control | Final mean | Seed SD (pp) | Δ vs matched (pp, 95% item CI) | Paired seed Δ SD (pp) | Δ vs 1× (pp, 95% item CI) | Mean late-checkpoint variance (pp²) |
|---|---|---:|---:|---:|---:|---:|---:|
| control | - | 24.28% | 2.21 | — | — | — | 6.56 |
| double | control | 25.72% | 1.37 | +1.44 [-0.43, +3.29] | 3.51 | +1.44 [-0.43, +3.29] | 2.62 |
| extra | double | 27.15% | 2.31 | +1.43 [-0.33, +3.24] | 3.26 | +2.87 [+1.05, +4.68] | 1.80 |
| lower-lr | double | 28.82% | 3.97 | +3.10 [+1.31, +4.92] | 4.85 | +4.54 [+2.78, +6.33] | 10.27 |
| long-warmdown | double | 24.20% | 1.07 | -1.52 [-3.18, +0.10] | 2.44 | -0.08 [-1.77, +1.64] | 3.96 |

The paired item bootstrap uses 20,000 stratified draws. Each draw resamples the same IDs across all six compared checkpoints and keeps the three observed seed pairs fixed. Seed SD and paired delta SD describe the observed spread across three runs.

## Final and late checkpoints

| Recipe | Seed | Slurm task | Step | Fraction | Official | Arithmetic /200 | GSM8K Easy /147 | Python Math /200 | MBPP Easy /91 | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 1 | `5229699_0` | 675 | 77.5% | 21.6574% | 19 | 39 | 99 | 1 | 5.1349092552e+16 | 2.8820660801e+18 |
| control | 1 | `5229699_0` | 725 | 83.2% | 22.1922% | 12 | 32 | 122 | 0 | 5.5152729037e+16 | 2.8858697166e+18 |
| control | 1 | `5229699_0` | 800 | 91.8% | 22.8173% | 15 | 42 | 106 | 2 | 6.0858183765e+16 | 2.8915751713e+18 |
| control | 1 | `5229699_0` | **871** | 100.0% | **22.6471%** | 26 | 31 | 113 | 0 | 6.6259347574e+16 | 2.8969763351e+18 |
| control | 2 | `5229699_1` | 675 | 77.5% | 18.3070% | 7 | 29 | 100 | 0 | 5.1349092552e+16 | 2.8820660801e+18 |
| control | 2 | `5229699_1` | 725 | 83.2% | 24.8929% | 44 | 42 | 98 | 0 | 5.5152729037e+16 | 2.8858697166e+18 |
| control | 2 | `5229699_1` | 800 | 91.8% | 21.8827% | 15 | 39 | 107 | 0 | 6.0858183765e+16 | 2.8915751713e+18 |
| control | 2 | `5229699_1` | **871** | 100.0% | **23.3929%** | 11 | 42 | 119 | 0 | 6.6259347574e+16 | 2.8969763351e+18 |
| control | 42 | `5229699_2` | 675 | 77.5% | 19.4422% | 10 | 32 | 102 | 0 | 5.1349092552e+16 | 2.8820660801e+18 |
| control | 42 | `5229699_2` | 725 | 83.2% | 23.1777% | 13 | 40 | 118 | 0 | 5.5152729037e+16 | 2.8858697166e+18 |
| control | 42 | `5229699_2` | 800 | 91.8% | 26.2475% | 19 | 41 | 133 | 1 | 6.0858183765e+16 | 2.8915751713e+18 |
| control | 42 | `5229699_2` | **871** | 100.0% | **26.7969%** | 33 | 36 | 128 | 2 | 6.6259347574e+16 | 2.8969763351e+18 |
| double | 1 | `5229699_3` | 1314 | 75.4% | 23.5324% | 7 | 39 | 126 | 1 | 9.9959566834e+16 | 2.9306765544e+18 |
| double | 1 | `5229699_3` | 1460 | 83.8% | 23.9975% | 17 | 41 | 117 | 1 | 1.1106618537e+17 | 2.9417831729e+18 |
| double | 1 | `5229699_3` | 1606 | 92.2% | 25.0774% | 25 | 40 | 119 | 1 | 1.2217280391e+17 | 2.9528897914e+18 |
| double | 1 | `5229699_3` | **1742** | 100.0% | **27.1430%** | 16 | 52 | 126 | 2 | 1.3251869515e+17 | 2.9632356827e+18 |
| double | 2 | `5229699_4` | 1314 | 75.4% | 27.9379% | 46 | 43 | 119 | 0 | 9.9959566834e+16 | 2.9306765544e+18 |
| double | 2 | `5229699_4` | 1460 | 83.8% | 26.0179% | 26 | 47 | 116 | 1 | 1.1106618537e+17 | 2.9417831729e+18 |
| double | 2 | `5229699_4` | 1606 | 92.2% | 24.8580% | 12 | 44 | 127 | 0 | 1.2217280391e+17 | 2.9528897914e+18 |
| double | 2 | `5229699_4` | **1742** | 100.0% | **25.6081%** | 22 | 49 | 114 | 1 | 1.3251869515e+17 | 2.9632356827e+18 |
| double | 42 | `5229699_5` | 1314 | 75.4% | 20.9320% | 14 | 34 | 105 | 1 | 9.9959566834e+16 | 2.9306765544e+18 |
| double | 42 | `5229699_5` | 1460 | 83.8% | 22.6821% | 11 | 39 | 113 | 2 | 1.1106618537e+17 | 2.9417831729e+18 |
| double | 42 | `5229699_5` | 1606 | 92.2% | 25.1531% | 17 | 50 | 114 | 1 | 1.2217280391e+17 | 2.9528897914e+18 |
| double | 42 | `5229699_5` | **1742** | 100.0% | **24.4031%** | 18 | 45 | 116 | 0 | 1.3251869515e+17 | 2.9632356827e+18 |
| extra | 1 | `5229699_6` | 1638 | 75.2% | 23.9873% | 12 | 38 | 126 | 1 | 1.2460713126e+17 | 2.9553241188e+18 |
| extra | 1 | `5229699_6` | 1820 | 83.6% | 25.1080% | 21 | 44 | 120 | 0 | 1.3845236807e+17 | 2.9691693556e+18 |
| extra | 1 | `5229699_6` | 2002 | 91.9% | 26.2083% | 16 | 49 | 127 | 0 | 1.5229760487e+17 | 2.9830145924e+18 |
| extra | 1 | `5229699_6` | **2178** | 100.0% | **24.8726%** | 19 | 46 | 113 | 2 | 1.6568640530e+17 | 2.9964033928e+18 |
| extra | 2 | `5229699_7` | 1638 | 75.2% | 25.7925% | 36 | 37 | 120 | 0 | 1.2460713126e+17 | 2.9553241188e+18 |
| extra | 2 | `5229699_7` | 1820 | 83.6% | 27.0630% | 21 | 48 | 128 | 1 | 1.3845236807e+17 | 2.9691693556e+18 |
| extra | 2 | `5229699_7` | 2002 | 91.9% | 29.3087% | 38 | 54 | 123 | 0 | 1.5229760487e+17 | 2.9830145924e+18 |
| extra | 2 | `5229699_7` | **2178** | 100.0% | **29.4889%** | 25 | 58 | 132 | 0 | 1.6568640530e+17 | 2.9964033928e+18 |
| extra | 42 | `5229699_8` | 1638 | 75.2% | 27.4176% | 33 | 42 | 127 | 1 | 1.2460713126e+17 | 2.9553241188e+18 |
| extra | 42 | `5229699_8` | 1820 | 83.6% | 25.7476% | 12 | 46 | 127 | 2 | 1.3845236807e+17 | 2.9691693556e+18 |
| extra | 42 | `5229699_8` | 2002 | 91.9% | 24.9176% | 20 | 42 | 120 | 1 | 1.5229760487e+17 | 2.9830145924e+18 |
| extra | 42 | `5229699_8` | **2178** | 100.0% | **27.0834%** | 16 | 54 | 125 | 1 | 1.6568640530e+17 | 2.9964033928e+18 |
| lower-lr | 1 | `5229699_9` | 1314 | 75.4% | 25.5469% | 25 | 36 | 126 | 2 | 9.9959566834e+16 | 2.9306765544e+18 |
| lower-lr | 1 | `5229699_9` | 1460 | 83.8% | 23.5077% | 24 | 44 | 102 | 1 | 1.1106618537e+17 | 2.9417831729e+18 |
| lower-lr | 1 | `5229699_9` | 1606 | 92.2% | 29.7679% | 51 | 47 | 121 | 1 | 1.2217280391e+17 | 2.9528897914e+18 |
| lower-lr | 1 | `5229699_9` | **1742** | 100.0% | **24.8973%** | 24 | 46 | 106 | 3 | 1.3251869515e+17 | 2.9632356827e+18 |
| lower-lr | 2 | `5229699_10` | 1314 | 75.4% | 22.4176% | 15 | 42 | 105 | 1 | 9.9959566834e+16 | 2.9306765544e+18 |
| lower-lr | 2 | `5229699_10` | 1460 | 83.8% | 25.0179% | 10 | 47 | 124 | 1 | 1.1106618537e+17 | 2.9417831729e+18 |
| lower-lr | 2 | `5229699_10` | 1606 | 92.2% | 30.2985% | 48 | 51 | 125 | 0 | 1.2217280391e+17 | 2.9528897914e+18 |
| lower-lr | 2 | `5229699_10` | **1742** | 100.0% | **32.8276%** | 68 | 50 | 120 | 3 | 1.3251869515e+17 | 2.9632356827e+18 |
| lower-lr | 42 | `5229699_11` | 1314 | 75.4% | 27.2825% | 17 | 49 | 128 | 3 | 9.9959566834e+16 | 2.9306765544e+18 |
| lower-lr | 42 | `5229699_11` | 1460 | 83.8% | 27.2475% | 28 | 41 | 132 | 1 | 1.1106618537e+17 | 2.9417831729e+18 |
| lower-lr | 42 | `5229699_11` | 1606 | 92.2% | 28.9482% | 32 | 51 | 128 | 1 | 1.2217280391e+17 | 2.9528897914e+18 |
| lower-lr | 42 | `5229699_11` | **1742** | 100.0% | **28.7229%** | 29 | 46 | 136 | 1 | 1.3251869515e+17 | 2.9632356827e+18 |
| long-warmdown | 1 | `5229699_12` | 1314 | 75.4% | 21.5672% | 7 | 32 | 122 | 0 | 9.9959566834e+16 | 2.9306765544e+18 |
| long-warmdown | 1 | `5229699_12` | 1460 | 83.8% | 23.3027% | 8 | 40 | 124 | 0 | 1.1106618537e+17 | 2.9417831729e+18 |
| long-warmdown | 1 | `5229699_12` | 1606 | 92.2% | 28.8377% | 39 | 43 | 131 | 1 | 1.2217280391e+17 | 2.9528897914e+18 |
| long-warmdown | 1 | `5229699_12` | **1742** | 100.0% | **23.1327%** | 14 | 39 | 118 | 0 | 1.3251869515e+17 | 2.9632356827e+18 |
| long-warmdown | 2 | `5229699_13` | 1314 | 75.4% | 24.3333% | 12 | 49 | 116 | 0 | 9.9959566834e+16 | 2.9306765544e+18 |
| long-warmdown | 2 | `5229699_13` | 1460 | 83.8% | 25.1327% | 11 | 44 | 128 | 1 | 1.1106618537e+17 | 2.9417831729e+18 |
| long-warmdown | 2 | `5229699_13` | 1606 | 92.2% | 23.3580% | 11 | 44 | 116 | 0 | 1.2217280391e+17 | 2.9528897914e+18 |
| long-warmdown | 2 | `5229699_13` | **1742** | 100.0% | **24.1880%** | 7 | 48 | 119 | 1 | 1.3251869515e+17 | 2.9632356827e+18 |
| long-warmdown | 42 | `5229699_14` | 1314 | 75.4% | 24.5876% | 7 | 38 | 138 | 0 | 9.9959566834e+16 | 2.9306765544e+18 |
| long-warmdown | 42 | `5229699_14` | 1460 | 83.8% | 24.0281% | 9 | 45 | 122 | 0 | 1.1106618537e+17 | 2.9417831729e+18 |
| long-warmdown | 42 | `5229699_14` | 1606 | 92.2% | 26.6081% | 19 | 49 | 125 | 1 | 1.2217280391e+17 | 2.9528897914e+18 |
| long-warmdown | 42 | `5229699_14` | **1742** | 100.0% | **25.2781%** | 9 | 50 | 123 | 1 | 1.3251869515e+17 | 2.9632356827e+18 |

## Checkpoint variation in the final quarter

| Recipe | Seed | Score variance (pp²) | Range (pp) | Adjacent changes (pp) | Change variance (pp²) |
|---|---:|---:|---:|---|---:|
| control | 1 | 0.27 | 1.16 | +0.53, +0.63, -0.17 | 0.19 |
| control | 2 | 7.97 | 6.59 | +6.59, -3.01, +1.51 | 23.05 |
| control | 42 | 11.43 | 7.35 | +3.74, +3.07, +0.55 | 2.82 |
| double | 1 | 2.58 | 3.61 | +0.47, +1.08, +2.07 | 0.65 |
| double | 2 | 1.72 | 3.08 | -1.92, -1.16, +0.75 | 1.89 |
| double | 42 | 3.55 | 4.22 | +1.75, +2.47, -0.75 | 2.86 |
| extra | 1 | 0.84 | 2.22 | +1.12, +1.10, -1.34 | 1.99 |
| extra | 2 | 3.22 | 3.70 | +1.27, +2.25, +0.18 | 1.07 |
| extra | 42 | 1.36 | 2.50 | -1.67, -0.83, +2.17 | 4.07 |
| lower-lr | 1 | 7.27 | 6.26 | -2.04, +6.26, -4.87 | 33.47 |
| lower-lr | 2 | 22.71 | 10.41 | +2.60, +5.28, +2.53 | 2.46 |
| lower-lr | 42 | 0.83 | 1.70 | -0.03, +1.70, -0.23 | 1.13 |
| long-warmdown | 1 | 10.13 | 7.27 | +1.74, +5.53, -5.70 | 32.69 |
| long-warmdown | 2 | 0.53 | 1.77 | +0.80, -1.77, +0.83 | 2.24 |
| long-warmdown | 42 | 1.24 | 2.58 | -0.56, +2.58, -1.33 | 4.29 |

The checkpoints within a run are correlated. The late-quarter sample variance describes the saved checkpoints and includes any trend during training. The fraction column uses the observed final update in each run.

## Recipe and compute

The 2× recipe reproduces W4 by doubling all source arguments. The MetaMathQA argument moves from 0.5 to 1.0, so this contrast includes both longer exposure and a broader MetaMathQA slice. The 2.5× recipe keeps the same distinct rows as 2× and repeats the leading fractions specified by the existing mixture loader. Both use the same 2,220-update cap; the trainer bases learning-rate progress on that cap even when it reaches the end of the training mixture earlier. Lower LR and longer warmdown each change one optimizer parameter relative to 2×. Lower LR changes the initial LR multiplier from 0.8 to 0.4. Longer warmdown changes the warmdown fraction from 0.50 to 0.75. All runs use fresh optimizers and 98,304 positions per update.

The shared pretraining stage records 2.830716987531854e+18 FLOPs. The new arms were capped at 1.688814599484211e+17 SFT FLOPs and used zero RL FLOPs. The 1× checkpoint weights came from Slurm tasks `5229385_0` (seed 1), `5229385_1` (seed 2), and `5229307_0` (seed 42). The schedule array evaluated those saved weights and trained and evaluated the new arms.

Kuma artifacts are under `/scratch/bche/cs433-sft-schedule-9796ab9`. Individual evaluations, per-item predictions, protected file hashes and checkpoint ledgers remain available there. The 23 protected source files match the pinned team baseline `a5c7c4a`. Its data-pipeline files `nanochat/datapipe.py` and `scripts/prepare_data.py` contain historical streaming changes relative to starter commit `706f357`. The schedule runner made no source modifications to Marin’s snapshot or to any protected paths. Hidden-test accuracy has not been measured.
