# FineMath substitution at two initialization seeds

Each seed compares 100% FineWeb with 60% FineWeb and 40% FineMath. Each arm used d12, 2,457 pretraining steps (9.968570500739236e17 FLOPs), and an identical 147-step optimizer-warm-start SFT diagnostic (5.964102008989286e16 FLOPs). The pretraining batch was 512 sequences of 1,024 tokens, distributed over four L40S GPUs. The official suite scored 638 problems with greedy decoding and equal weight per subset.

| Initialization seed | FineWeb / FineMath / CodeParrot | Base | Fixed SFT | Shared FineWeb BPB | Slurm tasks |
|---:|---|---:|---:|---:|---|
| 42 | 100/0/0 | 1.0102% | 9.6600% | 1.007629 | 5184157_147 and 5221211_2 |
| 42 | 60/40/0 | 0.9303% | 11.3402% | 1.029584 | 5225114_0 |
| 123 | 100/0/0 | 1.3503% | 8.0408% | 1.006459 | 5225635_0 |
| 123 | 60/40/0 | 0.8852% | 11.2095% | 1.029011 | 5225635_1 |

| Paired contrast | Base pp (95% item CI) | Fixed SFT pp (95% item CI) | Shared FineWeb BPB difference |
|---|---:|---:|---:|
| Seed 42 | -0.080 [-1.135, +0.975] | +1.680 [-1.026, +4.385] | +0.021955 |
| Seed 123 | -0.465 [-1.395, +0.420] | +3.169 [+0.403, +5.964] | +0.022552 |
| Seed 123 minus seed 42 | -0.385 [-1.746, +0.885] | +1.488 [-2.523, +5.477] | — |

The observed fixed-SFT effect was positive at both seeds. The seed-123 fixed-SFT item interval excludes zero. For comparison, the original seed-42 factorial report gave a fixed-SFT contrast of +1.680 [-1.025, +4.410] pp under the same resampling method. The table recalculates the intervals using 20,000 paired bootstrap draws within the four official subsets. The between-seed contrast resamples each item jointly across all four checkpoints. These intervals quantify item uncertainty conditional on the checkpoints. Two training-seed pairs cannot establish a population-level effect or reliably estimate training-seed variance. The shared FineWeb BPB contrasts are point estimates.

The seed-123 parameter digest was identical across the two arms and all eight ranks. The same-device seed-42 reference digest was generated at startup by the original initialization code. Every rank checked the seed-123 digest immediately before the first training forward pass and recorded a changed digest after the first optimizer update.

- Seed 42 reference SHA-256 `70a05513e9fbf260be54532806d23b94683f74245096be6ed3f3a39edd9d7411`
- Seed 123 SHA-256 `d8e5d23cd187b2d4ee70594256ac655d831723e228215ed830b232e537cb9ae6`

The override restored the same CPU and rank-local CUDA RNG states that the original initializer left behind. SFT ran in its own process with the original seed 42, the same data and order, and the four optimizer shards from its own pretraining arm. The pretraining input streams use a deterministic source schedule and each arm matched its historical counterpart's saved dataloader state. The recipe keeps the existing GPU kernel determinism settings.

New artifacts are under `/scratch/bche/cs433-pretraining-seedcheck-a5c7c4a`. The runner preserves the ledgers, input fingerprints, per-item predictions, initialization audits, Slurm receipts, and checkpoint checksums.
