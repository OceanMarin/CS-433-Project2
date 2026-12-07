# CS-433 pretraining cooldown results

The 0.25 cooldown was compared with the historical 0.65 cooldown within each mixture.
Each row uses one training seed and four L40S GPUs. The official score is the mean of the four subset accuracies.

| Training mixture | Cooldown ratio | Official base | Official fixed SFT | FineWeb BPB base | FineWeb BPB SFT | Training job |
|---|---:|---:|---:|---:|---:|---|
| fineweb | 0.65 | 1.0102% | 9.6600% | 1.007628 | 1.374373 | `5184157_147, base evaluation 5221211_2` |
| fineweb | 0.25 | 0.8852% | 9.3155% | 1.013641 | 1.276698 | `5225395_0` |
| 20-40-40 | 0.65 | 1.2602% | 10.9246% | 1.075781 | 1.426680 | `5221211_1` |
| 20-40-40 | 0.25 | 1.0901% | 11.7051% | 1.084043 | 1.344361 | `5225395_1` |

| Contrast | Official base (pp) | Official fixed SFT (pp) | FineWeb BPB base | FineWeb BPB SFT |
|---|---:|---:|---:|---:|
| FineWeb cooldown effect | -0.125 [-1.055, +0.805] | -0.345 [-2.929, +2.195] | +0.006013 [+0.005794, +0.006247] | -0.097675 [-0.099084, -0.096186] |
| 20/40/40 cooldown effect | -0.170 [-1.090, +0.715] | +0.780 [-2.148, +3.735] | +0.008262 [+0.007066, +0.009562] | -0.082318 [-0.085157, -0.079262] |
| Mixture × cooldown interaction | -0.045 [-1.440, +1.305] | +1.125 [-2.765, +5.034] | +0.002249 [+0.001207, +0.003409] | +0.015357 [+0.013810, +0.017067] |

Every cooldown effect is 0.25 minus 0.65. The interaction subtracts the FineWeb cooldown effect from the 20/40/40 cooldown effect. Lower BPB is better.

The official 95% percentile intervals use 20,000 paired resamples within the four public-validation subsets. All four checkpoints share each item draw. The BPB intervals use paired resamples of ten contiguous eight-batch blocks from the identical 10,485,760-position stream. They describe sensitivity to the measured stream, which can revisit documents. Training-seed uncertainty remains unmeasured.

The historical and new trajectories were also compared at updates 0, 250, 500 and 750, before either cooldown. The largest absolute separation in own-mixture BPB was 0.001272 on FineWeb and 0.002077 on 20/40/40. The paired intervals condition on the realized checkpoints and do not capture this run-to-run variation.

Each model ledger records 9.968570500739236e+17 FLOPs for 2,457 pretraining updates and 5.964102008989286e+16 FLOPs for 147 SFT updates, totaling 1.056498070163816e+18 FLOPs. The two new trainings account for 2.112996140327633e+18 FLOPs. The training ledger excludes evaluation.

| New job | Stage | State | Exit | Elapsed | Node |
|---|---|---|---|---|---|
| `5225395_0` | Train and evaluate | FAILED | 1:0 | 00:46:25 | kl017 |
| `5225395_1` | Train and evaluate | FAILED | 1:0 | 00:46:24 | kl019 |
| `5225927_0` | Resume evaluation | COMPLETED | 0:0 | 00:02:08 | kl019 |
| `5225927_1` | Resume evaluation | COMPLETED | 0:0 | 00:02:05 | kl019 |

The training array saved both base and SFT checkpoints and verified the complete base official evaluations. Its first FineWeb BPB passes stopped on a tensor-shape error. The recovery array reused the checkpoint and base evaluation artifacts and ran the remaining evaluations after flattening the loss and byte-mask tensors consistently.

The two new base and SFT checkpoints and their four optimizer shards per stage are under the arm directories in scratch. `checkpoints.sha256` verifies their contents. `comparison.json` retains all four official subset summaries, training ledgers and paired estimates.
