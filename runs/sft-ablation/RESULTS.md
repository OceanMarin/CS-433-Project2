# SFT ablations on the frozen 20/40/40 cooldown-0.25 base

Doubling the source passes gave the highest three-seed mean on the frozen 2,457-update development base, **28.92% versus 26.44% for sl192**. The **+2.49 percentage-point** difference has a paired item-bootstrap 95% interval of **[+0.43, +4.51]**. The three matched-seed differences are −2.71, +5.24 and +4.93 points. Their paired seed-level 95% t interval is **[−8.70, +13.67]**. GSM8K Easy and Python Math supplied the largest mean gains. Arithmetic accuracy remained variable, and average Arithmetic accuracy fell by 1.83 points.

## Runs

| Arm | Change relative to sl192 seed 42 | Task | SFT FLOP cap |
|---|---|---|---:|
| Context 384 | 384 positions per sequence, with 256 sequences per update and 16 per microbatch to preserve both token counts | `5229379_0` | 8.520145727127552e16 |
| Less MetaMathQA | Use the first 12.5% of MetaMathQA rather than the first 50% | `5229379_1` | 8.520145727127552e16 |
| More MBPP | Increase MBPP repeats from 8 to 32 | `5229379_2` | 8.520145727127552e16 |
| Double pass | Double the repeats or fractions of every source and raise the update cap from 1,120 to 2,220 | `5229379_3` | 1.6888145994842112e17 |
| Control seed 123 | Set the training-mixture permutation and Torch RNG to seed 123 | `5229379_4` | 8.520145727127552e16 |

Every run uses 6,144 positions per microbatch, 98,304 positions per optimizer update, a fresh optimizer, the same inherited learning rates and the same model context of 1,024. The training code stops at one pass over the specified repeated mixture or at the update cap. Changing context or mixture can change the number of steps actually taken and the amount of supervision per update. The double-pass arm keeps mixture proportions and uses the same schedule rule over a longer horizon. Every arm saves a checkpoint every 25 updates and at the end. The main comparison uses the final checkpoint. As a second comparison, the runner evaluates the checkpoint closest to 75% of the observed updates. Its archived control counterpart is step 650 of 871.

The seed follow-up uses the same settings at seeds 1 and 2 for every arm and the control. Array tasks `5229506_{5,7}`, `5229507_{6,8}`, `5229508_{9,11,13}`, and `5229509_{10,12,14}` are bound to the seeds in [arms.tsv](arms.tsv). The one-GPU lanes depend on the original jobs where needed to keep SFT concurrency at four. After the first two lanes completed, their slots went to the seed-control tasks in the last two arrays. The seed experiment sets the Torch RNG and the deterministic training mixture shuffle. The built-source slices and held-out order are fixed at each recipe. Seed 123 is a supplemental control outside the three-seed summaries.

## Three-seed end-of-run comparison

| Arm | Official mean | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ vs control (pp) | Paired item 95% CI (pp) | Paired seed 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sl192 | 26.44% | 2.12 | 17.67% | 28.34% | 57.17% | 2.56% | — | — | — |
| Context 384 | 21.80% | 0.40 | 5.50% | 18.82% | 60.67% | 2.20% | −4.64 | [−6.75, −2.52] | [−10.79, +1.51] |
| Less MetaMathQA | 22.83% | 2.54 | 15.00% | 18.37% | 56.50% | 1.47% | −3.60 | [−5.55, −1.67] | [−5.18, −2.03] |
| More MBPP | 25.69% | 3.26 | 17.17% | 29.93% | 53.83% | 1.83% | −0.74 | [−2.58, +1.04] | [−4.31, +2.82] |
| Double pass | **28.92%** | 2.43 | 15.83% | 33.56% | 63.00% | 3.30% | **+2.49** | [+0.43, +4.51] | [−8.70, +13.67] |

The item bootstrap uses 20,000 draws. It resamples matched public item IDs within each subset, applies the same item draw to all three paired seeds, and weights the four subset accuracies equally. That interval conditions on the six saved checkpoints per contrast. The seed-level interval uses a paired t interval with two degrees of freedom over the three per-seed score differences on the same validation suite. Both intervals are descriptive at this sample size. The changes in realized step count contribute to the recipe effects, particularly the earlier stop for less MetaMathQA and the step cap for context 384.

## Intermediate checkpoint comparison

Each intermediate uses the closest saved step to 75% of the arm's observed updates. The comparison uses the control's step 650 at the matching seed.

| Arm | Seed 1 | Seed 2 | Seed 42 | Mean | Δ vs intermediate control (pp) | Paired item 95% CI (pp) | Paired seed 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| sl192 | 27.96% | 22.60% | 22.88% | 24.48% | — | — | — |
| Context 384 | 19.86% | 19.07% | 20.48% | 19.80% | −4.67 | [−6.70, −2.70] | [−12.17, +2.82] |
| Less MetaMathQA | 17.60% | 20.65% | 20.28% | 19.51% | −4.97 | [−6.87, −3.09] | [−16.60, +6.66] |
| More MBPP | 19.83% | 22.79% | 29.56% | 24.06% | −0.42 | [−2.34, +1.51] | [−18.86, +18.02] |
| Double pass | 28.35% | 20.01% | 24.62% | 24.33% | −0.15 | [−2.05, +1.75] | [−5.66, +5.36] |

The higher-MBPP seed-42 checkpoint at step 675 passed 70/200 Arithmetic items and 3/91 MBPP items. At that same step, seeds 1 and 2 passed 14/200 and 13/200 Arithmetic items. Increasing MBPP exposure did not improve average MBPP accuracy at the final checkpoint.

## Calculator use and arithmetic across seeds

Each cell with three counts lists seeds 1, 2 and 42. The denominator is 200 Arithmetic items per seed. The raw replays matched their corresponding official solver outputs on all 638 items.

| Arm | Items emitting tool markers | Items with a correct calculator return | Correct final Arithmetic answers | Arithmetic seed SD (pp) |
|---|---:|---:|---:|---:|
| sl192 | 59 / 27 / 42 | 57 / 23 / 42 | 54 / 27 / 25 | 8.10 |
| Context 384 | 12 / 6 / 0 | 11 / 6 / 0 | 12 / 9 / 12 | 0.87 |
| Less MetaMathQA | 107 / 112 / 11 | 100 / 80 / 10 | 54 / 24 / 12 | 10.82 |
| More MBPP | 67 / 46 / 17 | 59 / 42 / 16 | 65 / 23 / 15 | 13.43 |
| Double pass | 32 / 58 / 36 | 23 / 55 / 35 | 18 / 47 / 30 | 7.29 |

Context 384 lowered the Arithmetic spread alongside a large drop in its mean. Reducing MetaMathQA increased calculator use substantially in seeds 1 and 2, yet 36 and 52 Arithmetic outputs in those seeds supplied a wrong later calculator value after a correct return. The double-pass recipe's higher overall mean coexists with a 9.0%–23.5% Arithmetic range across seeds. The audit supports a distinction between invoking the calculator, computing the right expression, and returning that value as the final answer.

## Per-run end-of-run scores and training ledgers

All rows inherit 9.968570500739236e17 pretraining FLOPs and charge zero RL FLOPs.

| Arm | Seed | Kuma task | SFT updates | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sl192 | 1 | `5229508_13` | 871 | 28.8420% | 54/200 | 37/147 | 122/200 | 2/91 | 6.6259347574e+16 | 1.0631163976e+18 |
| sl192 | 2 | `5229509_14` | 871 | 24.8275% | 27/200 | 45/147 | 106/200 | 2/91 | 6.6259347574e+16 | 1.0631163976e+18 |
| sl192 | 42 | `5226975_0` | 871 | 25.6371% | 25/200 | 43/147 | 115/200 | 3/91 | 6.6259347574e+16 | 1.0631163976e+18 |
| sl192 | 123 | `5229379_4` | 871 | 28.0979% | 32/200 | 51/147 | 119/200 | 2/91 | 6.6259347574e+16 | 1.0631163976e+18 |
| Context 384 | 1 | `5229508_9` | 1120 | 21.3607% | 12/200 | 23/147 | 121/200 | 3/91 | 8.5201457271e+16 | 1.0820585073e+18 |
| Context 384 | 2 | `5229509_10` | 1120 | 21.8811% | 9/200 | 29/147 | 120/200 | 3/91 | 8.5201457271e+16 | 1.0820585073e+18 |
| Context 384 | 42 | `5229379_0` | 1120 | 22.1471% | 12/200 | 31/147 | 123/200 | 0/91 | 8.5201457271e+16 | 1.0820585073e+18 |
| Less MetaMathQA | 1 | `5229506_7` | 702 | 25.7663% | 54/200 | 27/147 | 111/200 | 2/91 | 5.3403056254e+16 | 1.0502601063e+18 |
| Less MetaMathQA | 2 | `5229507_8` | 702 | 21.4014% | 24/200 | 25/147 | 111/200 | 1/91 | 5.3403056254e+16 | 1.0502601063e+18 |
| Less MetaMathQA | 42 | `5229379_1` | 702 | 21.3317% | 12/200 | 29/147 | 117/200 | 1/91 | 5.3403056254e+16 | 1.0502601063e+18 |
| More MBPP | 1 | `5229508_11` | 890 | 29.4176% | 65/200 | 42/147 | 111/200 | 1/91 | 6.7704729439e+16 | 1.0645617795e+18 |
| More MBPP | 2 | `5229509_12` | 890 | 24.2926% | 23/200 | 47/147 | 103/200 | 2/91 | 6.7704729439e+16 | 1.0645617795e+18 |
| More MBPP | 42 | `5229379_2` | 890 | 23.3624% | 15/200 | 43/147 | 109/200 | 2/91 | 6.7704729439e+16 | 1.0645617795e+18 |
| Double pass | 1 | `5229506_5` | 1742 | 26.1328% | 18/200 | 49/147 | 120/200 | 2/91 | 1.3251869515e+17 | 1.1293757452e+18 |
| Double pass | 2 | `5229507_6` | 1742 | 30.0718% | 47/200 | 46/147 | 120/200 | 5/91 | 1.3251869515e+17 | 1.1293757452e+18 |
| Double pass | 42 | `5229379_3` | 1742 | 30.5631% | 30/200 | 53/147 | 138/200 | 2/91 | 1.3251869515e+17 | 1.1293757452e+18 |

## Recipe recommendation

Advance the **double-pass 192-token recipe** to the full-budget comparison. Use `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, a fresh optimizer, `--max-seq-len 192 --batch-size 512 --device-batch-size 32 --num-iterations 2220 --save-every 25`, and the existing one-pass stopping logic. Select among official evaluations with matched seeds, with the final checkpoint as the primary comparison. At the observed 1,742 SFT steps, this recipe costs 1.3251869514871603e17 SFT FLOPs and projects **2.96323568268057e18** training FLOPs with 6,977 d12 pretraining steps. Even if all 2,220 steps run, its projected training cost is **2.999598447480275e18** FLOPs. The transfer remains unmeasured. The existing full-budget sl192 selection scored 26.7969% at 2.896976335106212e18 FLOPs and remains the measured full-budget result. [Full-budget sl192 results](../fullbudget-sl192/RESULTS.md)

All 15 W4 training tasks completed with exit code 0. The original array `5229372` exited before training because Torch interpreted `--run` as its own launcher flag, which the `5229379` submission corrected. The runner, accounting and result receipts are on Kuma at `/scratch/bche/cs433-sft-ablation-9796ab9/`. The two compact summaries are `results/verified.json` and `results/seeds.json`. The archived control checkpoint is `/scratch/bche/cs433-marin-integration-9796ab9/nanochat/chatsft_checkpoints/cd25/`. [Training data and the original raw replay](../sft-diagnosis/REPORT.md)
