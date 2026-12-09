# Code and TinyGSM ablations on the 6,977-update FineWeb base

**magicoder-64 led the experiment at 28.12% mean official validation score** across seeds 1, 2 and 42 (seed SD 3.06 pp). Its mean change from sl192 was +3.84 pp (paired item 95% interval [+2.03, +5.70]). Arithmetic changed by +6.17 pp, GSM8K Easy by +5.67 pp, Python Math by +3.17 pp and MBPP Easy by +0.37 pp. The official score averages the four subset accuracies equally over 638 problems.

## Design

- The frozen base contributes 2.830716987531854e+18 FLOPs. All runs use a fresh optimizer, 192 positions per sequence, 32 sequences per microbatch and 512 sequences per update. Training follows the sl192 one-pass stopping rule with a 1,120-update cap.
- The existing control uses `gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`.
- Magicoder-16 and Magicoder-64 append 8,688 and 34,752 rows, respectively, through repeats of the same filtered source. The original solution opens with Python code containing a top-level function. The filter keeps rows where sl192 rendering retains at least 32 Python tokens or the complete code block. The loader still applies its ordinary clipping rule.
- TinyGSM-half trains on the first 50% of the pipeline-shuffled TinyGSM training file.
- Changing the mixture changes the exposure to each source and may end training at a different update. The learning-rate schedule begins warmdown around update 560 based on the common cap, so final checkpoints can also end at different points in that schedule.
- The 1,120-update cap implies at most 8.52014573e+16 SFT FLOPs and 2.91591844e+18 total FLOPs. The ledger includes zero RL FLOPs for every checkpoint.
- The intermediate checkpoints use the saved update nearest 75% of each variant's observed final update, and update 650 of 871 for every control seed.

## Source evidence

Standard pipeline job `5229719` read 38,284 catalog Python rows, filtered 37,713, removed 0 duplicates and 0 evaluation overlaps, and wrote 543 train and 28 held-out rows. Source fingerprint `cdaa1a1f676eed3c435d55e10824191910a73f023bf9580b9d83ffd057dd0e65`. Catalog text and the renderer are unchanged. Selection uses rule-based checks and declares zero data FLOPs.

## Final checkpoint

| Arm | Seed | Slurm task | Updates | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 1 | `5229385_0` | 871 | 22.6471% | 26/200 | 31/147 | 113/200 | 0/91 | 6.62593476e+16 | 2.89697634e+18 |
| control | 2 | `5229385_1` | 871 | 23.3929% | 11/200 | 42/147 | 119/200 | 0/91 | 6.62593476e+16 | 2.89697634e+18 |
| control | 42 | `5229385_2` | 871 | 26.7969% | 33/200 | 36/147 | 128/200 | 2/91 | 6.62593476e+16 | 2.89697634e+18 |
| magicoder-16 | 1 | `5229724_0` | 888 | 25.6472% | 22/200 | 41/147 | 123/200 | 2/91 | 6.75525840e+16 | 2.89826957e+18 |
| magicoder-16 | 2 | `5229724_1` | 888 | 24.7228% | 24/200 | 41/147 | 118/200 | 0/91 | 6.75525840e+16 | 2.89826957e+18 |
| magicoder-16 | 42 | `5229724_2` | 888 | 23.5876% | 13/200 | 38/147 | 124/200 | 0/91 | 6.75525840e+16 | 2.89826957e+18 |
| magicoder-64 | 1 | `5229724_3` | 939 | 31.4772% | 57/200 | 40/147 | 136/200 | 2/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-64 | 2 | `5229724_4` | 939 | 27.3929% | 39/200 | 42/147 | 123/200 | 0/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-64 | 42 | `5229724_5` | 939 | 25.4933% | 11/200 | 52/147 | 120/200 | 1/91 | 7.14322932e+16 | 2.90214928e+18 |
| tinygsm-half | 1 | `5229684_6` | 578 | 20.3666% | 9/200 | 27/147 | 115/200 | 1/91 | 4.39700378e+16 | 2.87468703e+18 |
| tinygsm-half | 2 | `5229684_7` | 578 | 19.8971% | 18/200 | 31/147 | 99/200 | 0/91 | 4.39700378e+16 | 2.87468703e+18 |
| tinygsm-half | 42 | `5229684_8` | 578 | 19.7372% | 19/200 | 33/147 | 94/200 | 0/91 | 4.39700378e+16 | 2.87468703e+18 |

| Arm | Official mean ± seed SD | Official Δ [item 95% CI] | Paired seed deltas | Paired delta SD | Arithmetic Δ [CI], seed SD | GSM8K Easy Δ [CI], seed SD | Python Math Δ [CI], seed SD | MBPP Easy Δ [CI], seed SD |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| control | 24.2790% ± 2.212 pp | Reference | — | — | — | — | — | — |
| magicoder-16 | 24.6525% ± 1.032 pp | +0.374 [-1.350, +2.129] | +3.000, +1.330, -3.209 | 3.213 | -1.833 [-5.333, +1.667], 8.251 | +2.494 [-1.814, +7.029], 3.868 | +0.833 [-3.333, +5.000], 3.686 | +0.000 [-1.099, +1.099], 2.198 |
| magicoder-64 | 28.1211% ± 3.058 pp | +3.842 [+2.027, +5.695] | +8.830, +4.000, -1.304 | 5.069 | +6.167 [+2.500, +9.833], 14.886 | +5.669 [+1.361, +10.204], 5.456 | +3.167 [-1.167, +7.667], 7.816 | +0.366 [-0.733, +1.832], 1.679 |
| tinygsm-half | 20.0003% ± 0.327 pp | -4.279 [-5.967, -2.602] | -2.281, -3.496, -7.060 | 2.484 | -4.000 [-7.000, -1.000], 6.538 | -4.082 [-8.163, +0.000], 2.965 | -8.667 [-13.167, -4.167], 9.074 | -0.366 [-1.099, +0.000], 1.679 |

## Intermediate checkpoint

| Arm | Seed | Slurm task | Updates | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 1 | `5229684_9` | 650 | 20.5919% | 13/200 | 32/147 | 106/200 | 1/91 | 4.94472743e+16 | 2.88016426e+18 |
| control | 2 | `5229684_10` | 650 | 19.3768% | 12/200 | 30/147 | 100/200 | 1/91 | 4.94472743e+16 | 2.88016426e+18 |
| control | 42 | `5229684_11` | 650 | 19.8622% | 23/200 | 33/147 | 91/200 | 0/91 | 4.94472743e+16 | 2.88016426e+18 |
| magicoder-16 | 1 | `5229724_0` | 700 | 23.2067% | 30/200 | 29/147 | 114/200 | 1/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-16 | 2 | `5229724_1` | 700 | 22.2925% | 13/200 | 37/147 | 115/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-16 | 42 | `5229724_2` | 700 | 22.8376% | 27/200 | 38/147 | 104/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-64 | 1 | `5229724_3` | 700 | 24.1472% | 32/200 | 41/147 | 101/200 | 2/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-64 | 2 | `5229724_4` | 700 | 21.3827% | 18/200 | 39/147 | 100/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-64 | 42 | `5229724_5` | 700 | 22.1225% | 9/200 | 41/147 | 110/200 | 1/91 | 5.32509108e+16 | 2.88396790e+18 |
| tinygsm-half | 1 | `5229684_6` | 400 | 20.0918% | 15/200 | 27/147 | 109/200 | 0/91 | 3.04290919e+16 | 2.86114608e+18 |
| tinygsm-half | 2 | `5229684_7` | 400 | 23.5774% | 36/200 | 35/147 | 105/200 | 0/91 | 3.04290919e+16 | 2.86114608e+18 |
| tinygsm-half | 42 | `5229684_8` | 400 | 19.1718% | 31/200 | 26/147 | 87/200 | 0/91 | 3.04290919e+16 | 2.86114608e+18 |

| Arm | Official mean ± seed SD | Official Δ [item 95% CI] | Paired seed deltas | Paired delta SD | Arithmetic Δ [CI], seed SD | GSM8K Easy Δ [CI], seed SD | Python Math Δ [CI], seed SD | MBPP Easy Δ [CI], seed SD |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| control | 19.9436% ± 0.612 pp | Reference | — | — | — | — | — | — |
| magicoder-16 | 22.7789% ± 0.460 pp | +2.835 [+1.237, +4.417] | +2.615, +2.916, +2.975 | 0.193 | +3.667 [+0.500, +6.833], 4.252 | +2.041 [-1.587, +5.669], 3.600 | +6.000 [+1.833, +10.167], 1.803 | -0.366 [-1.832, +0.733], 0.634 |
| magicoder-64 | 22.5508% ± 1.431 pp | +2.607 [+0.982, +4.236] | +3.555, +2.006, +2.260 | 0.831 | +1.833 [-1.000, +4.833], 8.312 | +5.896 [+1.587, +9.977], 0.393 | +2.333 [-1.500, +6.167], 6.331 | +0.366 [-1.099, +1.832], 1.269 |
| tinygsm-half | 20.9470% ± 2.324 pp | +1.003 [-0.706, +2.707] | -0.500, +4.201, -0.690 | 2.771 | +5.667 [+2.500, +8.833], 5.686 | -1.587 [-5.669, +2.268], 4.374 | +0.667 [-3.667, +5.000], 2.363 | -0.733 [-1.832, +0.000], 0.634 |

## Interpretation and receipts

The paired item bootstrap uses 20,000 draws. It resamples shared item IDs within each subset and applies the same draw to all seed pairs. Intervals condition on the three trained seeds. The sample SDs measure observed seed variability. All changes and intervals are in percentage points, and the paired deltas follow seed order 1, 2, 42.

The nine variants used 5.48864745e+17 aggregate SFT FLOPs. The ledger totals above are per checkpoint. Kuma array `5229684` ran TinyGSM-half and three intermediate control evaluations. Array `5229724` ran the Magicoder variants. Raw official variant receipts, model metadata, input hashes, and per-item predictions are under `/scratch/bche/cs433-sft-code-9796ab9`. The final control receipts are in `/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9` from array `5229385`. The seed-42 control checkpoint was trained by `5229307_0`. All 23 protected files matched the local course source hashes.

Initial build `5229683` retained 15 training rows under the complete-conversation and short-function filter. Tasks `5229684_0` through `5229684_5` were stopped at startup after the low yield was verified. Their logs contain zero completed updates and they produced no scored checkpoint.

## W6b step-matched comparison and MBPP diagnostics

**magicoder-64 led the 939-update comparison at 28.12% mean official validation score**. The original Magicoder-64 scored 28.12%, the broader selection 27.65% and the step-matched sl192 control 25.34%.

The extended control gained +1.06 points versus the archived 871-update control. At equal compute, Magicoder-64 retained a +2.79 point mean gain. The broad arm's paired gains ranged from +2.25 to +2.41 points across the three seeds. On MBPP Easy the matched control passed 5/273 seed-item trials. Magicoder-64 passed 3/273 and the broad arm passed 3/273.

The two new arms use the frozen full-budget base, fresh optimizer, sl192 batches and seeds 1, 2 and 42. The private trainer stops at update 939 and keeps the original 1,120-update learning-rate horizon. The control continues through the loader's existing wraparound after its ordinary one-pass stop. The broad arm adds only the new source to the sl192 mixture. All matched comparisons use 98,304 positions per update. Update 700 is the prespecified intermediate comparison.

The 871-update scores come from the archived sl192 runs. The new control and archive showed small differences in the printed training loss starting at update 2 in all three seeds. The 871-to-939 comparison therefore includes replay variation.

Data build `5229929` read 38,284 Python catalog rows, filtered 37,639, removed 0 duplicates and 0 validation overlaps, and wrote 613 train and 32 held-out rows. The filter requires a top-level Python function in a parsable code block, a complete original render within 385 tokens, and ≥16 assistant targets at sl192 for cropped rows. The broad training set contains 309 rows shared with the strict selection and 304 additional rows. Conversations are unchanged and training still uses sl192. Selection declares zero data FLOPs.

The broad weight `72.75122349102773` selects 44,596 row instances with 1,878,853 pre-packing assistant targets at sl192. The selected Magicoder-64 mixture has 1,878,848 corresponding targets over 34,752 repeated row instances. Counts include assistant prose and end tokens where visible. They describe the selected mixture before packing and stopping at 939 updates.

### Final checkpoints

| Arm | Seed | Slurm task | Updates | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control-939 | 1 | `5229928_0` | 939 | 24.4627% | 26/200 | 43/147 | 109/200 | 1/91 | 7.14322932e+16 | 2.90214928e+18 |
| control-939 | 2 | `5229928_1` | 939 | 24.7374% | 16/200 | 43/147 | 119/200 | 2/91 | 7.14322932e+16 | 2.90214928e+18 |
| control-939 | 42 | `5229928_2` | 939 | 26.8071% | 31/200 | 39/147 | 126/200 | 2/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-64 | 1 | `5229724_3` | 939 | 31.4772% | 57/200 | 40/147 | 136/200 | 2/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-64 | 2 | `5229724_4` | 939 | 27.3929% | 39/200 | 42/147 | 123/200 | 0/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-64 | 42 | `5229724_5` | 939 | 25.4933% | 11/200 | 52/147 | 120/200 | 1/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-broad | 1 | `5229930_0` | 939 | 26.8725% | 32/200 | 41/147 | 125/200 | 1/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-broad | 2 | `5229930_1` | 939 | 27.0077% | 32/200 | 39/147 | 131/200 | 0/91 | 7.14322932e+16 | 2.90214928e+18 |
| magicoder-broad | 42 | `5229930_2` | 939 | 29.0571% | 54/200 | 39/147 | 121/200 | 2/91 | 7.14322932e+16 | 2.90214928e+18 |
| control-871 | 1 | `5229385_0` | 871 | 22.6471% | 26/200 | 31/147 | 113/200 | 0/91 | 6.62593476e+16 | 2.89697634e+18 |
| control-871 | 2 | `5229385_1` | 871 | 23.3929% | 11/200 | 42/147 | 119/200 | 0/91 | 6.62593476e+16 | 2.89697634e+18 |
| control-871 | 42 | `5229385_2` | 871 | 26.7969% | 33/200 | 36/147 | 128/200 | 2/91 | 6.62593476e+16 | 2.89697634e+18 |

The item interval is a paired stratified bootstrap over shared validation items, conditional on the three trained seeds. The paired seed interval is a t interval over three seed-paired score changes, with two degrees of freedom. Every contrast uses the same seeds and reports percentage-point changes.

| Comparison | Subset | Delta (pp) | Item 95% interval | Seed SD (pp) | Paired seed 95% interval |
|---|---|---:|---:|---:|---:|
| control-939 − control-871 | official | +1.057 | [-0.690, +2.806] | 0.936 | [-1.269, +3.383] |
| control-939 − control-871 | math/arithmetic | +0.500 | [-3.167, +4.167] | 1.803 | [-3.978, +4.978] |
| control-939 − control-871 | math/gsm8k_easy | +3.628 | [-0.454, +7.710] | 3.986 | [-6.274, +13.530] |
| control-939 − control-871 | code/python_math | -1.000 | [-5.000, +3.000] | 1.000 | [-3.484, +1.484] |
| control-939 − control-871 | code/mbpp_easy | +1.099 | [-0.733, +3.297] | 1.099 | [-1.631, +3.829] |
| magicoder-64 − control-939 | official | +2.785 | [+0.851, +4.778] | 4.166 | [-7.563, +13.134] |
| magicoder-64 − control-939 | math/arithmetic | +5.667 | [+2.000, +9.333] | 13.714 | [-28.402, +39.735] |
| magicoder-64 − control-939 | math/gsm8k_easy | +2.041 | [-2.721, +7.029] | 5.930 | [-12.691, +16.773] |
| magicoder-64 − control-939 | code/python_math | +4.167 | [-0.333, +8.833] | 8.461 | [-16.851, +25.184] |
| magicoder-64 − control-939 | code/mbpp_easy | -0.733 | [-2.564, +0.733] | 1.679 | [-4.902, +3.437] |
| magicoder-broad − control-939 | official | +2.310 | [+0.436, +4.171] | 0.087 | [+2.094, +2.526] |
| magicoder-broad − control-939 | math/arithmetic | +7.500 | [+3.667, +11.333] | 4.272 | [-3.112, +18.112] |
| magicoder-broad − control-939 | math/gsm8k_easy | -1.361 | [-5.442, +2.721] | 1.361 | [-4.740, +2.019] |
| magicoder-broad − control-939 | code/python_math | +3.833 | [-0.667, +8.500] | 5.575 | [-10.016, +17.683] |
| magicoder-broad − control-939 | code/mbpp_easy | -0.733 | [-2.198, +0.733] | 1.269 | [-3.885, +2.420] |
| magicoder-broad − magicoder-64 | official | -0.475 | [-2.285, +1.337] | 4.085 | [-10.623, +9.672] |
| magicoder-broad − magicoder-64 | math/arithmetic | +1.833 | [-1.833, +5.667] | 17.616 | [-41.928, +45.595] |
| magicoder-broad − magicoder-64 | math/gsm8k_easy | -3.401 | [-7.483, +0.459] | 4.906 | [-15.587, +8.785] |
| magicoder-broad − magicoder-64 | code/python_math | -0.333 | [-4.833, +4.333] | 4.805 | [-12.268, +11.602] |
| magicoder-broad − magicoder-64 | code/mbpp_easy | +0.000 | [-1.099, +1.099] | 1.099 | [-2.730, +2.730] |

### Intermediate checkpoints

| Arm | Seed | Slurm task | Updates | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control-939 | 1 | `5229928_0` | 700 | 27.3420% | 37/200 | 37/147 | 127/200 | 2/91 | 5.32509108e+16 | 2.88396790e+18 |
| control-939 | 2 | `5229928_1` | 700 | 24.0876% | 42/200 | 38/147 | 99/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |
| control-939 | 42 | `5229928_2` | 700 | 21.3724% | 7/200 | 36/147 | 115/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-64 | 1 | `5229724_3` | 700 | 24.1472% | 32/200 | 41/147 | 101/200 | 2/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-64 | 2 | `5229724_4` | 700 | 21.3827% | 18/200 | 39/147 | 100/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-64 | 42 | `5229724_5` | 700 | 22.1225% | 9/200 | 41/147 | 110/200 | 1/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-broad | 1 | `5229930_0` | 700 | 21.6777% | 6/200 | 40/147 | 113/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-broad | 2 | `5229930_1` | 700 | 21.3521% | 5/200 | 35/147 | 116/200 | 1/91 | 5.32509108e+16 | 2.88396790e+18 |
| magicoder-broad | 42 | `5229930_2` | 700 | 23.2228% | 21/200 | 41/147 | 109/200 | 0/91 | 5.32509108e+16 | 2.88396790e+18 |

| Comparison | Subset | Delta (pp) | Item 95% interval | Seed SD (pp) | Paired seed 95% interval |
|---|---|---:|---:|---:|---:|
| magicoder-64 − control-939 | official | -1.717 | [-3.569, +0.137] | 2.150 | [-7.058, +3.625] |
| magicoder-64 − control-939 | math/arithmetic | -4.500 | [-8.333, -0.833] | 6.727 | [-21.210, +12.210] |
| magicoder-64 − control-939 | math/gsm8k_easy | +2.268 | [-2.494, +7.029] | 1.416 | [-1.250, +5.785] |
| magicoder-64 − control-939 | code/python_math | -5.000 | [-9.000, -1.000] | 7.089 | [-22.609, +12.609] |
| magicoder-64 − control-939 | code/mbpp_easy | +0.366 | [-1.099, +1.832] | 0.634 | [-1.210, +1.942] |
| magicoder-broad − control-939 | official | -2.183 | [-3.977, -0.383] | 3.788 | [-11.592, +7.226] |
| magicoder-broad − control-939 | math/arithmetic | -9.000 | [-12.500, -5.667] | 13.937 | [-43.622, +25.622] |
| magicoder-broad − control-939 | math/gsm8k_easy | +1.134 | [-3.401, +5.669] | 2.832 | [-5.902, +8.169] |
| magicoder-broad − control-939 | code/python_math | -0.500 | [-4.500, +3.500] | 8.047 | [-20.489, +19.489] |
| magicoder-broad − control-939 | code/mbpp_easy | -0.366 | [-1.832, +0.733] | 1.679 | [-4.536, +3.804] |
| magicoder-broad − magicoder-64 | official | -0.467 | [-2.159, +1.264] | 1.824 | [-4.999, +4.065] |
| magicoder-broad − magicoder-64 | math/arithmetic | -4.500 | [-7.000, -2.000] | 9.657 | [-28.488, +19.488] |
| magicoder-broad − magicoder-64 | math/gsm8k_easy | -1.134 | [-5.896, +3.628] | 1.416 | [-4.652, +2.384] |
| magicoder-broad − magicoder-64 | code/python_math | +4.500 | [+0.333, +8.667] | 4.444 | [-6.540, +15.540] |
| magicoder-broad − magicoder-64 | code/mbpp_easy | -0.733 | [-1.832, +0.000] | 1.679 | [-4.902, +3.437] |

### MBPP Easy failures

The existing failure audit reran all nine matched arm-seed combinations through the official full-suite decoding configuration. Every regenerated output matched its archived official output. Failure categories are exclusive. The final cap column counts all completions that reached the limit. The transition table aggregates 91 matched item pairs per seed.

| Arm | Seed | Pass | Syntax/empty | Entry point | Logic | Other runtime | Resource limit | Incomplete at cap | Other | At cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control-939 | 1 | 1 | 31 | 1 | 22 | 26 | 0 | 10 | 0 | 10 |
| control-939 | 2 | 2 | 27 | 1 | 25 | 31 | 1 | 4 | 0 | 4 |
| control-939 | 42 | 2 | 28 | 1 | 28 | 27 | 0 | 5 | 0 | 5 |
| magicoder-64 | 1 | 2 | 29 | 2 | 16 | 30 | 2 | 10 | 0 | 10 |
| magicoder-64 | 2 | 0 | 33 | 2 | 18 | 22 | 0 | 16 | 0 | 16 |
| magicoder-64 | 42 | 1 | 24 | 1 | 22 | 23 | 1 | 19 | 0 | 19 |
| magicoder-broad | 1 | 1 | 28 | 2 | 26 | 29 | 0 | 5 | 0 | 5 |
| magicoder-broad | 2 | 0 | 24 | 3 | 22 | 30 | 0 | 12 | 0 | 13 |
| magicoder-broad | 42 | 2 | 27 | 1 | 24 | 25 | 0 | 12 | 0 | 12 |

| Arm vs control-939 | Failed → passed by original category | Passed → failed by new category |
|---|---|---|
| magicoder-64 | logic/assertion 1 | cap with incomplete code 1, logic/assertion 1, syntax/empty 1 |
| magicoder-broad | logic/assertion 1 | other runtime error 2, syntax/empty 1 |

Control Slurm array `5229928`, broad Slurm array `5229930`. The raw captures, official item predictions, ledgers, input checksums and job receipts are under `/scratch/bche/cs433-sft-code-followup-9796ab9`.

