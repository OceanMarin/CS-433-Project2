# CS-433 FineMath curriculum results

Each curriculum uses 1,474 FineWeb updates and 983 FineMath updates. The high-FineMath block contains 737 of 1,228 updates from FineMath and the low-FineMath block contains 246 of 1,229. The arms swap the two block schedules while preserving the order of the packed batches within each source.

All eight rank-by-source packed input/target digests matched across the two arms. Each model consumed 772,800,512 FineWeb and 515,375,104 FineMath target positions. The exposure difference was zero for each rank and source.

| Arm | Official base | Official fixed SFT | Shared FineWeb base BPB | Job |
|---|---:|---:|---:|---|
| Front-loaded FineMath | 1.0102% | 12.3403% | 1.038429 | `5226743_0` |
| Late-loaded FineMath | 1.4303% | 10.9900% | 1.049468 | `5226743_1` |
| Historical mixed 60/40 | 0.9303% | 11.3402% | 1.029584 | `5225114_0` |
| Historical 11.7051% best | 1.0901% | 11.7051% | 1.084043 | `5225395_1` |

| Contrast | Base pp (paired 95% CI) | Fixed-SFT pp (paired 95% CI) |
|---|---:|---:|
| front - late | -0.420 [-1.315, +0.465] | +1.350 [-1.446, +4.135] |
| front - mixed | +0.080 [-0.805, +0.965] | +1.000 [-1.830, +3.850] |
| late - mixed | +0.500 [-0.600, +1.645] | -0.350 [-3.081, +2.400] |
| front - best | -0.080 [-0.965, +0.805] | +0.635 [-2.160, +3.445] |
| late - best | +0.340 [-0.760, +1.475] | -0.715 [-3.596, +2.214] |

Front minus late on shared FineWeb BPB was -0.011039 [-0.011435, -0.010619] (paired 95% interval, lower BPB is better). The BPB interval resamples ten contiguous blocks of eight batches from the identical 10,485,760-position sample. The score intervals pair the same item within each of the four equally weighted official validation subsets. Both use 20,000 replicates and condition on the trained models. Training-seed variability remains unmeasured.

The archived 60/40 model packs a continuously mixed document stream. The historical best also uses CodeParrot and a different cooldown ratio. Both supply context for the two curricula.

Each new model ledger records `9.968570500739236e17` pretraining FLOPs and `5.964102008989286e16` SFT FLOPs, for `1.0564980701638164e18` training FLOPs. The warmup and cooldown continued across the source-schedule boundary.

The new base models and all four rank optimizer shards per arm are under `/scratch/bche/cs433-pretraining-curriculum-a5c7c4a/<arm>/base_checkpoints/d12/`. The compact evidence archive includes the per-rank stream audits, full per-item predictions, stage ledgers, and Slurm receipts.
