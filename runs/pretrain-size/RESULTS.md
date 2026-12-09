# Iso-FLOP model size sweep

**d14 with Combo B tail update 100 had the highest mean in the sweep, 38.10% at 2.999941072080e18 total training FLOPs.** d16 led at tail update 75 with 35.97%. FineWeb and FineMath BPB decreased through d16, while CodeParrot BPB reached its minimum at d14.

The 20/40/40 FineWeb/FineMath/CodeParrot bases use the same source builds, seed 42, a 512 × 1,024 global batch, full attention, and a 0.25 pretraining warmdown. Combo B uses SFT seeds 1, 2 and 42, a 2,220-update parent schedule, and a 150-update tail schedule stopped at 100. The d14 and d16 parent runs stop at their budget caps.

| Depth | Width | Total params | Scaling params | Positions | Positions / scaling param | Pretrain FLOPs | Parent cap | FineWeb BPB | FineMath BPB | CodeParrot BPB | Tail 75 | Tail 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d10 | 640 | 195,952,986 | 70,123,820 | 5,667,028,992 | 80.81 | 2.830036436295e+18 | 2,220 | 1.057584 | 0.706468 | 0.475727 | 31.64% | 29.74% |
| d12 | 768 | 286,261,730 | 110,100,912 | 3,657,957,376 | 33.22 | 2.830716987532e+18 | 2,125 | 1.037104 | 0.688012 | 0.463122 | 28.56% | 29.97% |
| d14 | 896 | 399,114,882 | 164,233,804 | 2,483,552,256 | 15.12 | 2.830116177932e+18 | 1,416 | 1.029604 | 0.681892 | 0.443826 | 35.11% | 38.10% |
| d16 | 1024 | 536,871,738 | 234,881,792 | 1,756,889,088 | 7.48 | 2.829676289609e+18 | 975 | 1.027989 | 0.680304 | 0.460205 | 35.97% | 35.21% |

The course planner counts Transformer matrices plus the LM head as scaling parameters. Each BPB domain uses 10,485,760 held-out positions using the same tokenizer, packing and four-rank layout. Packed input and target hashes are verified across the completed probes. RL and data selection use 0 FLOPs.

| Depth | Tail updates | SFT seed | Parent updates | Official | Arithmetic | GSM8K easy | Python math | MBPP easy | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d10 | 75 | 1 | 1,742 | 32.54% | 29.50% | 32.65% | 62.50% | 5.49% | 8.919955947730e+16 | 2.919235995772e+18 |
| d10 | 75 | 2 | 1,742 | 30.16% | 23.00% | 36.73% | 56.50% | 4.40% | 8.919955947730e+16 | 2.919235995772e+18 |
| d10 | 75 | 42 | 1,742 | 32.21% | 38.50% | 29.25% | 60.00% | 1.10% | 8.919955947730e+16 | 2.919235995772e+18 |
| d10 | 75 | Mean |  | 31.64% | 30.33% | 32.88% | 59.67% | 3.66% |  |  |
| d10 | 100 | 1 | 1,742 | 31.43% | 22.50% | 34.01% | 67.00% | 2.20% | 9.042685115970e+16 | 2.920463287454e+18 |
| d10 | 100 | 2 | 1,742 | 26.97% | 19.50% | 28.57% | 56.50% | 3.30% | 9.042685115970e+16 | 2.920463287454e+18 |
| d10 | 100 | 42 | 1,742 | 30.83% | 33.50% | 26.53% | 60.00% | 3.30% | 9.042685115970e+16 | 2.920463287454e+18 |
| d10 | 100 | Mean |  | 29.74% | 25.17% | 29.71% | 61.17% | 2.93% |  |  |
| d12 | 75 | 1 | 1,742 | 26.69% | 18.50% | 25.17% | 56.50% | 6.59% | 1.382241498767e+17 | 2.968941137409e+18 |
| d12 | 75 | 2 | 1,742 | 29.10% | 26.50% | 31.29% | 57.50% | 1.10% | 1.382241498767e+17 | 2.968941137409e+18 |
| d12 | 75 | 42 | 1,742 | 29.89% | 34.50% | 31.97% | 52.00% | 1.10% | 1.382241498767e+17 | 2.968941137409e+18 |
| d12 | 75 | Mean |  | 28.56% | 26.50% | 29.48% | 55.33% | 2.93% |  |  |
| d12 | 100 | 1 | 1,742 | 34.09% | 40.00% | 36.05% | 57.00% | 3.30% | 1.401259681194e+17 | 2.970842955651e+18 |
| d12 | 100 | 2 | 1,742 | 27.67% | 21.00% | 28.57% | 60.00% | 1.10% | 1.401259681194e+17 | 2.970842955651e+18 |
| d12 | 100 | 42 | 1,742 | 28.15% | 14.50% | 34.69% | 59.00% | 4.40% | 1.401259681194e+17 | 2.970842955651e+18 |
| d12 | 100 | Mean |  | 29.97% | 25.17% | 33.11% | 58.67% | 2.93% |  |  |
| d14 | 75 | 1 | 1,416 | 36.02% | 46.50% | 31.29% | 63.00% | 3.30% | 1.670243516980e+17 | 2.997140529630e+18 |
| d14 | 75 | 2 | 1,416 | 32.44% | 32.50% | 31.97% | 62.00% | 3.30% | 1.670243516980e+17 | 2.997140529630e+18 |
| d14 | 75 | 42 | 1,416 | 36.86% | 47.50% | 32.65% | 64.00% | 3.30% | 1.670243516980e+17 | 2.997140529630e+18 |
| d14 | 75 | Mean |  | 35.11% | 42.17% | 31.97% | 63.00% | 3.30% |  |  |
| d14 | 100 | 1 | 1,416 | 36.84% | 42.50% | 32.65% | 64.50% | 7.69% | 1.698248941476e+17 | 2.999941072080e+18 |
| d14 | 100 | 2 | 1,416 | 37.85% | 47.00% | 40.82% | 62.50% | 1.10% | 1.698248941476e+17 | 2.999941072080e+18 |
| d14 | 100 | 42 | 1,416 | 39.60% | 46.00% | 37.41% | 69.50% | 5.49% | 1.698248941476e+17 | 2.999941072080e+18 |
| d14 | 100 | Mean |  | 38.10% | 45.17% | 36.96% | 65.50% | 4.76% |  |  |
| d16 | 75 | 1 | 975 | 37.05% | 52.50% | 31.29% | 60.00% | 4.40% | 1.662466486174e+17 | 2.995922938227e+18 |
| d16 | 75 | 2 | 975 | 37.41% | 58.00% | 29.93% | 59.50% | 2.20% | 1.662466486174e+17 | 2.995922938227e+18 |
| d16 | 75 | 42 | 975 | 33.44% | 40.00% | 31.97% | 58.50% | 3.30% | 1.662466486174e+17 | 2.995922938227e+18 |
| d16 | 75 | Mean |  | 35.97% | 50.17% | 31.07% | 59.33% | 3.30% |  |  |
| d16 | 100 | 1 | 975 | 34.48% | 36.00% | 34.01% | 63.50% | 4.40% | 1.702049021559e+17 | 2.999881191765e+18 |
| d16 | 100 | 2 | 975 | 36.09% | 45.00% | 29.25% | 63.50% | 6.59% | 1.702049021559e+17 | 2.999881191765e+18 |
| d16 | 100 | 42 | 975 | 35.07% | 31.00% | 31.97% | 74.00% | 3.30% | 1.702049021559e+17 | 2.999881191765e+18 |
| d16 | 100 | Mean |  | 35.21% | 37.33% | 31.75% | 67.00% | 4.76% |  |  |

Deltas use the same tail checkpoint and SFT seeds on the FineWeb d12 reference. The paired 95% item intervals resample within subsets. The paired 95% seed intervals use three SFT seed deltas and do not estimate pretraining-seed variance.

| Depth | Tail updates | Delta (pp) | Item interval (pp) | Seed interval (pp) | Seed SD (pp) |
|---|---:|---:|---:|---:|---:|
| d10 | 75 | +2.95 | [+0.79, +5.13] | [-0.98, +6.89] | 1.29 |
| d10 | 100 | -0.54 | [-2.78, +1.68] | [-14.75, +13.67] | 2.42 |
| d12 | 75 | -0.12 | [-2.21, +1.99] | [-5.87, +5.62] | 1.67 |
| d12 | 100 | -0.32 | [-2.65, +2.07] | [-10.15, +9.52] | 3.58 |
| d14 | 75 | +6.43 | [+4.22, +8.68] | [-0.42, +13.27] | 2.35 |
| d14 | 100 | +7.81 | [+5.53, +10.14] | [-6.92, +22.55] | 1.40 |
| d16 | 75 | +7.28 | [+5.20, +9.40] | [+3.52, +11.05] | 2.19 |
| d16 | 100 | +4.93 | [+2.69, +7.20] | [-6.54, +16.39] | 0.81 |

At tail update 75, d16 has the highest observed mean, 35.97%.

At tail update 100, d14 has the highest observed mean, 38.10%.

At the same tail checkpoint, the paired d14 minus d16 comparison gives the following 95% intervals. At tail update 100, d14 leads in each of the three matched SFT seeds. The seed interval includes zero.

| Tail updates | d14 minus d16 (pp) | Item interval (pp) | Seed interval (pp) |
|---|---:|---:|---:|
| 75 | −0.86 | [−3.05, +1.34] | [−11.28, +9.56] |
| 100 | +2.89 | [+0.63, +5.14] | [−0.73, +6.51] |

Each depth uses one pretraining seed. The official score measures base size with its budget-constrained SFT allocation. The d14 and d16 parent runs consumed 1,416 and 975 updates per seed, respectively. The BPB measurements isolate the base checkpoints on matched held-out positions.

## Batch size and data passes

All four bases trained with 32 sequences per GPU and four accumulated microbatches. Both new bases saved model weights and all four optimizer shards at each 1,000-update checkpoint and at the final update. Rank 0 logged these peak CUDA allocations and source epoch counters at the final training update.

| Depth | Pretraining updates | Peak CUDA allocation (MiB) | FineWeb epoch | FineMath epoch | CodeParrot epoch |
|---|---:|---:|---:|---:|---:|
| d10 | 10,809 | 11,747.18 | 2 | 4 | 4 |
| d12 | 6,977 | 16,027.21 | 1 | 3 | 3 |
| d14 | 4,737 | 21,295.48 | 1 | 2 | 2 |
| d16 | 3,351 | 27,294.42 | 1 | 2 | 1 |

The counters record the pass reached, including any partial final pass. Smaller models processed more positions and reached later passes of the shared sources at the same pretraining FLOP target.

## Size curves

The score panels show the three individual SFT seeds as small points and their means as connected markers. The BPB panels show one base checkpoint per depth. Scaling parameters count Transformer matrices and the language-model head.

[Size curves](size-curve.svg) · [Plot source](plot_curve.py)

## Kuma receipts

```text
5229533_0|fullbudget-pretrain|COMPLETED|0:0|02:12:11|kl002
5229533_1|fullbudget-pretrain|COMPLETED|0:0|02:16:43|kl005
5230045_0|pretrain-size|COMPLETED|0:0|02:12:34|kl005
5230045_1|pretrain-size|COMPLETED|0:0|01:50:43|kl005
5230047_0|size-combo-d10|COMPLETED|0:0|00:18:28|kl012
5230047_1|size-combo-d10|COMPLETED|0:0|00:18:51|kl019
5230047_2|size-combo-d10|COMPLETED|0:0|00:18:30|kl020
5230049_0|size-combo-d16|COMPLETED|0:0|00:30:23|kl005
5230049_1|size-combo-d16|COMPLETED|0:0|00:30:39|kl005
5230049_2|size-combo-d16|COMPLETED|0:0|00:30:32|kl005
5230260_0|base-selection-d12|COMPLETED|0:0|00:29:38|kl003
5230260_1|base-selection-d12|COMPLETED|0:0|00:29:15|kl006
5230260_2|base-selection-d12|COMPLETED|0:0|00:29:16|kl011
5230319_0|base-selection-d14|COMPLETED|0:0|00:33:57|kl019
5230319_1|base-selection-d14|COMPLETED|0:0|00:32:57|kl007
5230319_2|base-selection-d14|COMPLETED|0:0|00:33:45|kl003
```

Evidence and runner files are under `/scratch/bche/cs433-pretrain-size-9796ab9`.
