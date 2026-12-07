# CS-433 pretraining matrix LR results

The 60/40/0 arms used 2,457 d12 pretraining updates with cooldown 0.65 and a matched, optimizer-warm-start 147-update SFT diagnostic. The SFT Muon group LR started at 0.016 in each case, with identical per-shape optimizer multipliers.

| Peak matrix LR | Base greedy | Fixed SFT greedy | Shared FineWeb BPB | Own-mixture BPB | State |
|---|---:|---:|---:|---:|---|
| 0.01 | 1.3954% | 11.6993% | 1.032435 | 0.986112 | `5225628_0` |
| 0.04 | 0.7151% | 9.7996% | 1.032461 | 0.986083 | `5225628_1` |
| 0.02, 60/40/0 | 0.9303% | 11.3402% | 1.029584 | 0.982734 | `5225114_0` |
| 0.02, 100/0/0 | 1.0102% | 9.6600% | 1.007629 | 1.007628 | `5184157_147`, `5221211_2` |

| Peak matrix LR difference | Base change pp (95% CI) | SFT change pp (95% CI) | Shared FineWeb BPB change |
|---|---:|---:|---:|
| 0.01 − 0.02 | +0.465 [-0.430, +1.395] | +0.359 [-2.535, +3.240] | +0.002851 |
| 0.04 − 0.02 | -0.215 [-0.906, +0.465] | -1.541 [-4.215, +1.109] | +0.002877 |
| 0.01 − 0.04 | +0.680 [-0.250, +1.656] | +1.900 [-1.144, +4.980] | -0.000026 |

Both treatment arms completed. Their logged training losses and endpoint BPB checks stayed finite.

Score differences use percentage points. The 95% intervals use 20,000 paired resamples within the four official subsets. They measure validation-item uncertainty for these checkpoints. Training-seed variability remains unmeasured. The 100/0/0 archive provides mixture context.

The common FineWeb BPB replay used 80 held-out batches per rank, four ranks and 10,485,760 token positions. Each completed treatment used 9.968570500739236e17 pretraining FLOPs plus 5.964102008989286e16 SFT FLOPs.
