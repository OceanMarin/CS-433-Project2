# W19 d14 pretraining optimization

**Verdict.** No tested arm met the five-seed promise gate. All four arms (`a-s42` half batch, `b-s42` matrix LR 0.03, `c-s42` matrix LR 0.014, `d-s42` 13×912) stopped after the three-seed screening stage (none reached +2.00 pp or a 0.005 BPB drop). On the nine-evaluation screening endpoint against W2's 38.63%, `a-s42` scored **38.64%** (+0.00 pp, item [−1.53, +1.54]), `b-s42` scored **34.95%** (−3.68 pp, item [−5.25, −2.15]), `c-s42` scored **32.48%** (−6.15 pp, item [−7.86, −4.45]), and `d-s42` scored **34.26%** (−4.37 pp, item [−5.93, −2.81]). Max lineage FLOPs is 2.999941072080077e18 (within 3e18).

Kuma evidence root `/scratch/bche/cs433-pretrain-opt-d14-ctx_b6b936d6af34`. W2 seeds 1, 2 and 42 use the historical final-recipe evaluations. W17 job `5234981` supplies seeds 3 and 4 from `/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e/d14`.

All arms use the exact W2 20/40/40 corpus and tokenizer, 1,024 positions per sequence, full attention, and warmdown 0.25. The preflight verifies the original fingerprints and the 3e18 lineage cap. At half batch the trainer scales the Muon and AdamW rates and the Muon weight decay by the square root of the batch ratio. The SFT runner follows W10b with the 2,220-update parent and 150-update tail schedules, parent LR fraction 0.8 and tail LR fraction 0.4. The parent stop is capped at W2's 1,416 steps and the tail stops at 100.

| Arm | Depth × width | Parameters | Tokens per update | Effective matrix LR | Pretrain steps | Pretrain FLOPs | SFT parent stop | Total FLOPs at tail 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 14 × 896 | 399,114,882 | 262,144 | 0.01414214 | 9,474 | 2830116177932451840 | 1416 | 2999941072080076800 |
| B | 14 × 896 | 399,114,882 | 524,288 | 0.03000000 | 4,737 | 2830116177932451840 | 1416 | 2999941072080076800 |
| C | 14 × 896 | 399,114,882 | 524,288 | 0.01400000 | 4,737 | 2830116177932451840 | 1416 | 2999941072080076800 |
| D | 13 × 912 | 398,712,364 | 524,288 | 0.02000000 | 4,892 | 2830297440605700096 | 1416 | 2994752070101237760 |

D uses six 152-wide heads and 0.10% fewer total parameters than W2. Matching pretraining FLOPs gives D 3.27% more training positions, with the same SFT update count. Its lower cost per position also lowers total lineage FLOPs.

To reproduce on Kuma, stage the study scripts in a fresh scratch directory under `runner/` and run `bash runner/submit.sh screen`. After jobs finish, `bash runner/advance.sh` applies the gates and regenerates this report. The selector uses the preserved W10b runner and fixed W2/W17 evidence paths.

## Jobs

| Arm and init | Pretrain + BPB | Screening SFT | Full SFT extension | Seed-123 SFT | Complete official evaluations |
|---|---|---|---|---|---:|
| a-s42 | `5234988` | `5234990` | — | — | 9 |
| b-s42 | `5234992` | `5234994` | — | — | 9 |
| c-s42 | `5234996` | `5234998` | — | — | 9 |
| d-s42 | `5235000` | `5235002` | — | — | 9 |

## Screening and held-out BPB

The screening endpoint pairs the nine seed-tail evaluations against the same nine W2 evaluations. An arm advances at +2 pp or a BPB drop of 0.005 or more in at least one of the three domains. Each BPB uses 10,485,760 held-out positions per domain with identical ordered input/target digests and byte counts.

| Arm and init | FineWeb BPB | FineMath BPB | CodeParrot BPB | Screening Δ (pp) | Largest BPB drop | Gate |
|---|---:|---:|---:|---:|---:|---|
| W2 | 1.029535 | 0.681865 | 0.443802 | — | — | — |
| a-s42 | 1.029015 | 0.683033 | 0.445815 | +0.00 | +0.000520 | Stop after screening |
| b-s42 | 1.032290 | 0.685882 | 0.449401 | -3.68 | -0.002755 | Stop after screening |
| c-s42 | 1.028728 | 0.680832 | 0.441692 | -6.15 | +0.002110 | Stop after screening |
| d-s42 | 1.031102 | 0.686383 | 0.448547 | -4.37 | -0.001567 | Stop after screening |

## Official means and paired intervals

Primary means give equal weight to all five SFT seeds and tails 50, 75 and 100. The table also shows the nine-evaluation screening means and tail 75 alone. Paired 95% item intervals use 20,000 stratified bootstrap draws with shared item identities across checkpoints. Paired 95% seed intervals use a t interval over the seed-level differences. A seed-42 arm qualifies for replication at +3 pp on the full primary endpoint when the item interval is above zero. Seed-123 rows compare with the same original W2 checkpoint.

| Arm and init | Seeds | Tails | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ (pp) | Item 95% CI | SFT seed 95% CI |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| W2 | Screen (3) | 50/75/100 | 38.63% | 52.50% | 34.54% | 62.61% | 4.88% | — | — | — |
| W2 | Screen (3) | 75 | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% | — | — | — |
| W2 | Full (5) | 50/75/100 | 37.71% | 50.47% | 34.78% | 61.27% | 4.32% | — | — | — |
| W2 | Full (5) | 75 | 38.36% | 52.80% | 34.83% | 61.20% | 4.62% | — | — | — |
| a-s42 | Screen (3) | 50/75/100 | 38.64% | 54.67% | 33.48% | 62.61% | 3.79% | +0.00 | [-1.53, +1.54] | [-10.50, +10.51] |
| a-s42 | Screen (3) | 75 | 37.98% | 54.33% | 31.97% | 62.33% | 3.30% | -1.57 | [-3.80, +0.69] | [-12.23, +9.09] |
| b-s42 | Screen (3) | 50/75/100 | 34.95% | 43.61% | 32.65% | 59.89% | 3.66% | -3.68 | [-5.25, -2.15] | [-14.95, +7.59] |
| b-s42 | Screen (3) | 75 | 35.09% | 45.33% | 33.33% | 57.67% | 4.03% | -4.46 | [-6.64, -2.30] | [-14.58, +5.66] |
| c-s42 | Screen (3) | 50/75/100 | 32.48% | 30.61% | 36.28% | 59.61% | 3.42% | -6.15 | [-7.86, -4.45] | [-14.58, +2.27] |
| c-s42 | Screen (3) | 75 | 32.03% | 32.17% | 35.37% | 57.67% | 2.93% | -7.52 | [-9.84, -5.17] | [-9.99, -5.05] |
| d-s42 | Screen (3) | 50/75/100 | 34.26% | 41.17% | 31.37% | 61.83% | 2.69% | -4.37 | [-5.93, -2.81] | [-7.60, -1.14] |
| d-s42 | Screen (3) | 75 | 34.38% | 43.50% | 31.29% | 60.17% | 2.56% | -5.17 | [-7.38, -3.02] | [-10.31, -0.04] |

### Validation-selected checkpoint peaks

- `W2` (screen 3): best individual checkpoint 41.28% (seed 2, tail 50); across 5 seeds 41.73% (seed 3, tail 75).
- `a-s42`: best individual checkpoint 44.54% (seed 2, tail 50).
- `b-s42`: best individual checkpoint 39.08% (seed 1, tail 75).
- `c-s42`: best individual checkpoint 34.84% (seed 1, tail 100).
- `d-s42`: best individual checkpoint 36.67% (seed 42, tail 50).

## Checkpoint scores and arithmetic calculator use

Calculator counts record complete request spans in the official generations. Items with at least one request are counted out of 200 Arithmetic items.

| Arm and init | Seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Items calling | Calls | Total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W2 | 1 | 50 | 34.77% | 44.00% | 31.29% | 60.50% | 3.30% | 140 | 178 | 2.994339987180749e+18 |
| W2 | 1 | 75 | 40.30% | 56.50% | 34.69% | 64.50% | 5.49% | 163 | 218 | 2.997140529630413e+18 |
| W2 | 1 | 100 | 34.75% | 37.50% | 34.01% | 62.00% | 5.49% | 144 | 229 | 2.999941072080077e+18 |
| W2 | 2 | 50 | 41.28% | 60.00% | 36.73% | 64.00% | 4.40% | 158 | 180 | 2.994339987180749e+18 |
| W2 | 2 | 75 | 38.39% | 55.50% | 32.65% | 61.00% | 4.40% | 151 | 182 | 2.997140529630413e+18 |
| W2 | 2 | 100 | 40.36% | 59.50% | 36.05% | 61.50% | 4.40% | 175 | 215 | 2.999941072080077e+18 |
| W2 | 42 | 50 | 38.05% | 46.50% | 34.01% | 64.00% | 7.69% | 162 | 217 | 2.994339987180749e+18 |
| W2 | 42 | 75 | 39.98% | 53.50% | 37.41% | 63.50% | 5.49% | 162 | 199 | 2.997140529630413e+18 |
| W2 | 42 | 100 | 39.83% | 59.50% | 34.01% | 62.50% | 3.30% | 174 | 222 | 2.999941072080077e+18 |
| W2 | 3 | 50 | 39.29% | 58.00% | 36.05% | 56.50% | 6.59% | 170 | 243 | 2.994339987180749e+18 |
| W2 | 3 | 75 | 41.73% | 63.50% | 37.41% | 60.50% | 5.49% | 167 | 203 | 2.997140529630413e+18 |
| W2 | 3 | 100 | 39.77% | 60.50% | 38.78% | 56.50% | 3.30% | 152 | 190 | 2.999941072080077e+18 |
| W2 | 4 | 50 | 32.39% | 31.00% | 35.37% | 61.00% | 2.20% | 152 | 255 | 2.994339987180749e+18 |
| W2 | 4 | 75 | 31.42% | 35.00% | 31.97% | 56.50% | 2.20% | 137 | 206 | 2.997140529630413e+18 |
| W2 | 4 | 100 | 33.35% | 36.50% | 31.29% | 64.50% | 1.10% | 151 | 245 | 2.999941072080077e+18 |
