# Full-budget base selection under Combo B

**Mixed d14 with Combo B at tail update 100 scored 38.10% over seeds 1, 2 and 42**, compared with 30.28% for FineWeb d12 and 29.97% for mixed d12 at the same update. The d14 gain over FineWeb was **+7.81 percentage points**, with a paired item 95% interval of **[+5.53, +10.14]** and a paired seed interval of **[−6.92, +22.55]**. All three matched seed differences were positive. The d14 parent used **1,416** SFT updates and the complete lineage used **2.999941072080077e18** FLOPs.

## Fixed SFT recipe and compute limits

The parent uses `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, a fresh optimizer and the existing 2,220-update LR schedule. The tail starts a fresh optimizer with learning rates 0.3, 0.008 and 0.02 for embedding, unembedding and matrix parameters, and uses `gsm8k:16,mbpp:8,tinygsm:0.125`. It retains W5's 150-update LR schedule and stops after 100 updates. Every update has 98,304 positions, from 16 microbatches of 32 sequences × 192 positions on one L40S. The runner saves tail checkpoints every 25 updates and officially evaluates updates 50, 75 and 100.

| W2 base | Pretraining updates | Verified pretraining FLOPs | FLOPs / SFT update | Parent stop cap after reserving 100 for the tail | Total training FLOPs at cap |
|---|---:|---:|---:|---:|---:|
| Mixed d12 | 6,977 | 2,830,716,987,531,853,824 | 76,072,729,706,496 | 2,125 | 2,999,978,811,128,807,424 |
| Mixed d14 | 4,737 | 2,830,116,177,932,451,840 | 112,021,697,986,560 | 1,416 | 2,999,941,072,080,076,800 |

The budget uses each model's `estimate_flops()` with the final W2 checkpoint's model configuration. The parent LR schedule horizon is 2,220 in both cases. The d14 budget requires a shorter parent prefix, and the runner stops that optimizer at the affordable update.

The protected course-file hashes matched the baseline. Both mixed bases use the same tokenizer files, approved SFT source fingerprints and inherited parent learning-rate arguments as the FineWeb Combo B run. The SFT runner reads the W2 checkpoint files through a symlink. Parent and tail checkpoints, logs and evaluations go to `/scratch/bche/cs433-base-selection-9796ab9/`.

The FineWeb d12 reference used pretraining warmdown 0.65, while both mixed bases used 0.25. The d12 comparison is between complete pretraining recipes at the same depth and update count. The d14 comparison also changes depth, pretraining steps and affordable SFT parent length.

## Official validation means

| Base | Checkpoint | Official | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---|---:|---:|---:|---:|---:|---:|
| FineWeb d12 | parent | 25.72% | 1.37 | 9.33% | 33.11% | 59.33% | 1.10% |
| Mixed d12 | parent | 28.88% | 1.00 | 16.67% | 35.37% | 59.83% | 3.66% |
| Mixed d14 | parent | 34.18% | 6.89 | 35.83% | 35.37% | 61.50% | 4.03% |
| FineWeb d12 | 50 | 28.72% | 3.98 | 25.17% | 32.43% | 55.83% | 1.47% |
| Mixed d12 | 50 | 31.42% | 3.61 | 34.67% | 33.33% | 55.83% | 1.83% |
| Mixed d14 | 50 | 36.78% | 3.05 | 45.17% | 32.88% | 66.50% | 2.56% |
| FineWeb d12 | 75 | 28.68% | 0.73 | 25.00% | 31.29% | 57.33% | 1.10% |
| Mixed d12 | 75 | 28.56% | 1.67 | 26.50% | 29.48% | 55.33% | 2.93% |
| Mixed d14 | 75 | 35.11% | 2.35 | 42.17% | 31.97% | 63.00% | 3.30% |
| FineWeb d12 | 100 | 30.28% | 4.57 | 30.50% | 32.20% | 57.33% | 1.10% |
| Mixed d12 | 100 | 29.97% | 3.58 | 25.17% | 33.11% | 58.67% | 2.93% |
| Mixed d14 | 100 | 38.10% | 1.40 | 45.17% | 36.96% | 65.50% | 4.76% |

Mixed d14 at update 100 led the three-seed means. Against FineWeb at the same update, its Arithmetic accuracy rose by 14.67 points, Python Math by 8.17, GSM8K Easy by 4.76 and MBPP Easy by 3.66. Its final tail improved on the capped parent in all three seeds, by +10.46, +1.10 and +0.18 points. Mixed d12's highest mean came at tail update 50. At update 100 its mean was 0.32 points below FineWeb.

## Paired differences versus FineWeb at the same checkpoint

The differences below are in percentage points, in seed order 1, 2 and 42. The item intervals use 20,000 paired stratified draws with the same sampled validation IDs across seeds. The seed intervals are paired t intervals on three seed differences, on the fixed validation set. All 24 new evaluations covered the same 638 items and used the official solver configuration.

| Mixed base | Checkpoint | Differences by seed | Mean difference | Item 95% CI | Seed 95% CI |
|---|---|---|---:|---:|---:|
| d12 | parent | +0.61, +3.67, +5.22 | +3.17 | [+1.11, +5.25] | [−2.66, +8.99] |
| d12 | 50 | −4.58, +3.57, +9.09 | +2.69 | [+0.53, +4.88] | [−14.38, +19.77] |
| d12 | 75 | −2.57, +0.17, +2.03 | −0.12 | [−2.21, +1.99] | [−5.87, +5.62] |
| d12 | 100 | +0.62, −4.66, +3.09 | −0.32 | [−2.65, +2.07] | [−10.15, +9.52] |
| d14 | parent | −0.77, +11.15, +15.02 | +8.47 | [+6.34, +10.57] | [−11.98, +28.91] |
| d14 | 50 | +0.74, +13.67, +9.75 | +8.05 | [+5.70, +10.44] | [−8.41, +24.52] |
| d14 | 75 | +6.76, +3.52, +9.00 | +6.43 | [+4.22, +8.68] | [−0.42, +13.27] |
| d14 | 100 | +3.37, +5.53, +14.55 | +7.81 | [+5.53, +10.14] | [−6.92, +22.55] |

The mixed d14 tail at update 100 improved on FineWeb in all three matched seeds. Its gain was also positive at updates 50 and 75 in all three seeds. The wide seed intervals reflect the spread of the paired differences, especially the seed-42 gains. Across late checkpoints 50, 75 and 100, max–min score spread by seed was 7.40, 2.31 and 7.38 points for d12 and 2.77, 7.63 and 3.41 for d14.

## Per-seed scores and ledgers

| Mixed base | Seed | Kuma task | Checkpoint | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic calculator items |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| d12 | 1 | `5230260_0` | parent | 27.7520% | 24/200 | 50/147 | 119/200 | 5/91 | 19/200 |
| d12 | 1 | `5230260_0` | 50 | 28.7475% | 58/200 | 41/147 | 114/200 | 1/91 | 125/200 |
| d12 | 1 | `5230260_0` | 75 | 26.6909% | 37/200 | 37/147 | 113/200 | 6/91 | 163/200 |
| d12 | 1 | `5230260_0` | 100 | 34.0878% | 80/200 | 53/147 | 114/200 | 3/91 | 162/200 |
| d12 | 2 | `5230260_1` | parent | 29.2782% | 44/200 | 55/147 | 111/200 | 2/91 | 51/200 |
| d12 | 2 | `5230260_1` | 50 | 29.9729% | 53/200 | 51/147 | 113/200 | 2/91 | 146/200 |
| d12 | 2 | `5230260_1` | 75 | 29.0979% | 53/200 | 46/147 | 115/200 | 1/91 | 160/200 |
| d12 | 2 | `5230260_1` | 100 | 27.6676% | 42/200 | 42/147 | 120/200 | 1/91 | 165/200 |
| d12 | 42 | `5230260_2` | parent | 29.6226% | 32/200 | 51/147 | 129/200 | 3/91 | 26/200 |
| d12 | 42 | `5230260_2` | 50 | 35.5282% | 97/200 | 55/147 | 108/200 | 2/91 | 146/200 |
| d12 | 42 | `5230260_2` | 75 | 29.8929% | 69/200 | 47/147 | 104/200 | 1/91 | 99/200 |
| d12 | 42 | `5230260_2` | 100 | 28.1474% | 29/200 | 51/147 | 118/200 | 4/91 | 44/200 |
| d14 | 1 | `5230319_0` | parent | 26.3726% | 21/200 | 51/147 | 114/200 | 3/91 | 6/200 |
| d14 | 1 | `5230319_0` | 50 | 34.0674% | 71/200 | 47/147 | 131/200 | 3/91 | 150/200 |
| d14 | 1 | `5230319_0` | 75 | 36.0223% | 93/200 | 46/147 | 126/200 | 3/91 | 171/200 |
| d14 | 1 | `5230319_0` | 100 | 36.8363% | 85/200 | 48/147 | 129/200 | 7/91 | 171/200 |
| d14 | 2 | `5230319_1` | parent | 36.7578% | 89/200 | 54/147 | 125/200 | 3/91 | 96/200 |
| d14 | 2 | `5230319_1` | 50 | 40.0733% | 108/200 | 56/147 | 132/200 | 2/91 | 169/200 |
| d14 | 2 | `5230319_1` | 75 | 32.4424% | 65/200 | 47/147 | 124/200 | 3/91 | 170/200 |
| d14 | 2 | `5230319_1` | 100 | 37.8538% | 94/200 | 60/147 | 125/200 | 1/91 | 185/200 |
| d14 | 42 | `5230319_2` | parent | 39.4221% | 105/200 | 51/147 | 130/200 | 5/91 | 105/200 |
| d14 | 42 | `5230319_2` | 50 | 36.1923% | 92/200 | 42/147 | 136/200 | 2/91 | 172/200 |
| d14 | 42 | `5230319_2` | 75 | 36.8624% | 95/200 | 48/147 | 128/200 | 3/91 | 134/200 |
| d14 | 42 | `5230319_2` | 100 | 39.6024% | 92/200 | 55/147 | 139/200 | 5/91 | 158/200 |

| Mixed base | Checkpoint | Actual parent updates | Parent SFT FLOPs | Tail SFT FLOPs | Total FLOPs |
|---|---|---:|---:|---:|---:|
| d12 | parent | 1,742 | 1.3251869515e+17 | 0.0000000000e+0 | 2.9632356826806e+18 |
| d12 | 50 | 1,742 | 1.3251869515e+17 | 3.8036364853e+15 | 2.9670393191659e+18 |
| d12 | 75 | 1,742 | 1.3251869515e+17 | 5.7054547280e+15 | 2.9689411374086e+18 |
| d12 | 100 | 1,742 | 1.3251869515e+17 | 7.6072729706e+15 | 2.9708429556512e+18 |
| d14 | parent | 1,416 | 1.5862272435e+17 | 0.0000000000e+0 | 2.9887389022814e+18 |
| d14 | 50 | 1,416 | 1.5862272435e+17 | 5.6010848993e+15 | 2.9943399871807e+18 |
| d14 | 75 | 1,416 | 1.5862272435e+17 | 8.4016273490e+15 | 2.9971405296304e+18 |
| d14 | 100 | 1,416 | 1.5862272435e+17 | 1.1202169799e+16 | 2.9999410720801e+18 |

All d12 parents reached the ordinary one-pass stop at 1,742 updates and all d14 parents reached the 1,416-update cap. Pretraining is counted once per lineage. RL and data-selection FLOPs were zero. At d14 tail update 100 the exact integer accounting totals **2,999,941,072,080,076,800 FLOPs**, leaving 58,927,919,923,200 FLOPs under the 3e18 limit.

## Selection

Use **mixed d14 with Combo B at update 100** as the recipe candidate by three-seed mean. Seed scores were 36.84%, 37.85% and 39.60%. The highest individual checkpoint was `sft:B-s2:50` on d14, at **40.07%** and **2.99434e18** FLOPs. That peak is a validation-selected checkpoint. The three-seed mean at update 100 exceeded the mean at 50 by 1.32 points.

W2's parent base jobs were `5229533_0` and `5229533_1`. All six SFT tasks in arrays `5230260` and `5230319` completed with exit code 0. Reports and per-item receipts are under `/scratch/bche/cs433-base-selection-9796ab9/`. Each depth has `preflight.json`, `job-receipts.psv`, `results/verified.json` and its checkpoint tree. [FineWeb Combo B reference](../sft-combo/RESULTS.md)
