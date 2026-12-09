# W18 MBPP-style CodeParrot selection

**Both selected-CodeParrot arms scored below the historical W2 lineage at tail 75.** The historical W2 mean was **39.55%** over SFT seeds 1, 2 and 42.
**A-s42 scored 30.21% (-9.34 pp)**, with paired item 95% CI [-11.63, -7.06] pp and paired SFT-seed 95% CI [-16.40, -2.28] pp.
**B-s42 scored 31.31% (-8.24 pp)**, with paired item 95% CI [-10.45, -6.04] pp and paired SFT-seed 95% CI [-15.17, -1.31] pp.

W18, like W17, compares against the historical W2 pretraining lineage only. W22 measured W2-recipe rebuild gaps of 6.9 to 9.3 pp below historical W2 at tail 75. The W18 gaps therefore combine potential selection effects with base-lineage and execution variation. The contemporaneous 20/40/40 controls of W21, W24, W29 and W31 will provide the fair reference. [W22 variance audit](../variance-audit/RESULTS.md)

Both arms use the original d14 architecture, 4,737 pretraining updates, warmdown 0.25, 20% FineWeb and 40% FineMath. A uses a 40% selected CodeParrot share. B uses 20% selected CodeParrot and 20% CodeParrot with overlap and held-out exclusions. All weights are nominal token shares measured by the data loader before packing. Both CodeParrot builds use the same eight catalog shards as W2 and the standard course pipeline.

Scratch root `/scratch/bche/cs433-pretrain-code-select-ctx_407bd4bf4c9a`. Pretraining uses 2.830116177932452e+18 FLOPs. The parent and tail follow the historical W10b runner. All 45 evaluation ledgers passed the strict 3.0e+18 limit. The measured maximum was 2.999941072080077e+18 FLOPs.

- mbpp-errors-job-id `42650301`
- sft-job-id-A-s42 `5235234`
- sft-job-id-B-s42 `5235238`
- train-job-id-A-s42 `5235232`
- train-job-id-B-s42 `5235236`
- W2 seeds 3 and 4 supplied by W17 Kuma job `5234981`.
- Jed corpus build `42609903` followed a spill-file audit that found two rows changed by stale buffered reads across shards. The successful build supplied the eight registered shards as one stream through the existing course pipeline. Jed job `42614355` first audited the W2 predictions.

[Scheduler receipts](evidence/scheduler.psv) · [Selection receipt](evidence/selection.json) · [Corpus audit](evidence/capacity.json) · [Compute preflight](evidence/preflight.json)

## Final-corpus audit

The CPU scan covered 387,350 raw rows. It flagged 2,422 rows sharing a 13-gram, including 53 above the selection threshold.

| Reference | Items | Distinct 13-grams | Raw matching rows |
|---|---:|---:|---:|
| mbpp_easy | 91 | 71,203 | 2,146 |
| python_math | 200 | 4,432 | 0 |
| mbpp_test | 500 | 20,854 | 1,458 |
| humaneval | 164 | 23,624 | 1,271 |
| mbpp_plus | 378 | 20,318 | 898 |
| humaneval_plus | 164 | 24,811 | 1,252 |

Matching rows can appear in more than one reference column. Both final corpus splits were checked against the exclusion digests and the course-normalized held-out identities, with zero matches. The course validation filter also ran with its unchanged short-question fallback.

| CodeParrot source | Split | Documents | BPE tokens | BPE tokens with BOS | Sum with per-document cap at 1,025 |
|---|---|---:|---:|---:|---:|
| selected | train | 21,655 | 23,689,695 | 23,711,350 | 18,210,104 |
| selected | val | 2,000 | 2,217,998 | 2,219,998 | 1,697,156 |
| unfiltered | train | 377,328 | 1,871,675,817 | 1,872,053,145 | 355,225,661 |
| unfiltered | val | 2,000 | 10,122,974 | 10,124,974 | 1,888,506 |

The selector retained entire source documents. The 20 lowest training-document SHA-256 digests identify the samples, with score, line count, token count and an excerpt in [samples.json](evidence/samples.json).

| Arm | CodeParrot stream | Final epoch cursor | Prepacking BPE tokens with BOS |
|---|---|---:|---:|
| W2 | codeparrot_fullbudget | 2 | 652,947,861 |
| A-s42 | codeparrot_w18_selected | 65 | 433,821,672 |
| B-s42 | codeparrot_w18_selected | 39 | 260,332,105 |
| B-s42 | codeparrot_w18_unfiltered | 1 | 260,836,701 |

Epoch counters start at one and advance when a source wraps. The cursors and token totals come from the rank-0 saved dataloader state and include prefetch. Packed training positions include the effects of cropping. The selected files retain a much larger fraction of their tokens under the per-document cap, so the same nominal CodeParrot weight can produce a different effective share of packed training positions.

## Official validation

| Arm | Endpoint | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic items using calculator / 200 | Total arithmetic calculator calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W2 | Tail 75 (primary) | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% | 158.67 | 199.67 |
| W2 | Tail 50 | 38.04% | 50.17% | 34.01% | 62.83% | 5.13% | 153.33 | 191.67 |
| W2 | Tail 100 | 38.31% | 52.17% | 34.69% | 62.00% | 4.40% | 164.33 | 222.00 |
| A-s42 | Tail 75 (primary) | 30.21% | 30.83% | 27.89% | 60.67% | 1.47% | 114.67 | 161.00 |
| A-s42 | Tail 50 | 31.84% | 30.67% | 32.20% | 62.67% | 1.83% | 129.33 | 183.67 |
| A-s42 | Tail 100 | 31.00% | 31.17% | 31.75% | 60.00% | 1.10% | 128.67 | 181.67 |
| B-s42 | Tail 75 (primary) | 31.31% | 33.33% | 29.48% | 59.50% | 2.93% | 135.33 | 229.00 |
| B-s42 | Tail 50 | 31.31% | 31.00% | 29.93% | 61.00% | 3.30% | 134.00 | 220.67 |
| B-s42 | Tail 100 | 30.66% | 28.33% | 28.80% | 63.67% | 1.83% | 132.33 | 205.00 |

### Validation-selected peaks over the measured tails

| Arm | Best tail by three-seed mean | Mean official | Best individual primary-cohort evaluation |
|---|---:|---:|---|
| W2 | 75 | 39.55% | 41.28% (seed 2, tail 50) |
| A-s42 | 50 | 31.84% | 33.96% (seed 1, tail 50) |
| B-s42 | 75 | 31.31% | 34.65% (seed 1, tail 75) |

### Individual evaluations for seeds 1, 2 and 42

| Arm | SFT seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic items using calculator | Calls | Total FLOPs |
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
| A-s42 | 1 | 50 | 33.96% | 40.50% | 32.65% | 60.50% | 2.20% | 129 | 172 | 2.994339987180749e+18 |
| A-s42 | 1 | 75 | 32.78% | 41.50% | 29.93% | 57.50% | 2.20% | 141 | 189 | 2.997140529630413e+18 |
| A-s42 | 1 | 100 | 30.20% | 29.00% | 34.69% | 56.00% | 1.10% | 122 | 166 | 2.999941072080077e+18 |
| A-s42 | 2 | 50 | 31.34% | 24.00% | 32.65% | 66.50% | 2.20% | 107 | 150 | 2.994339987180749e+18 |
| A-s42 | 2 | 75 | 25.77% | 11.00% | 24.49% | 66.50% | 1.10% | 67 | 119 | 2.997140529630413e+18 |
| A-s42 | 2 | 100 | 29.50% | 24.00% | 27.89% | 65.00% | 1.10% | 96 | 154 | 2.999941072080077e+18 |
| A-s42 | 42 | 50 | 30.22% | 27.50% | 31.29% | 61.00% | 1.10% | 152 | 229 | 2.994339987180749e+18 |
| A-s42 | 42 | 75 | 32.09% | 40.00% | 29.25% | 58.00% | 1.10% | 136 | 175 | 2.997140529630413e+18 |
| A-s42 | 42 | 100 | 33.31% | 40.50% | 32.65% | 59.00% | 1.10% | 168 | 225 | 2.999941072080077e+18 |
| B-s42 | 1 | 50 | 31.41% | 44.00% | 29.93% | 49.50% | 2.20% | 132 | 177 | 2.994339987180749e+18 |
| B-s42 | 1 | 75 | 34.65% | 51.00% | 31.29% | 53.00% | 3.30% | 152 | 207 | 2.997140529630413e+18 |
| B-s42 | 1 | 100 | 33.67% | 54.50% | 21.09% | 58.00% | 1.10% | 165 | 212 | 2.999941072080077e+18 |
| B-s42 | 2 | 50 | 32.61% | 27.50% | 32.65% | 67.00% | 3.30% | 165 | 286 | 2.994339987180749e+18 |
| B-s42 | 2 | 75 | 30.50% | 27.50% | 27.21% | 64.00% | 3.30% | 166 | 315 | 2.997140529630413e+18 |
| B-s42 | 2 | 100 | 29.22% | 18.00% | 31.29% | 66.50% | 1.10% | 157 | 268 | 2.999941072080077e+18 |
| B-s42 | 42 | 50 | 29.90% | 21.50% | 27.21% | 66.50% | 4.40% | 105 | 199 | 2.994339987180749e+18 |
| B-s42 | 42 | 75 | 28.78% | 21.50% | 29.93% | 61.50% | 2.20% | 88 | 165 | 2.997140529630413e+18 |
| B-s42 | 42 | 100 | 29.08% | 12.50% | 34.01% | 66.50% | 3.30% | 75 | 135 | 2.999941072080077e+18 |

### Additional SFT seeds 3 and 4

| Arm | SFT seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic items using calculator | Calls | Total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W2 | 3 | 50 | 39.29% | 58.00% | 36.05% | 56.50% | 6.59% | 170 | 243 | 2.994339987180749e+18 |
| W2 | 3 | 75 | 41.73% | 63.50% | 37.41% | 60.50% | 5.49% | 167 | 203 | 2.997140529630413e+18 |
| W2 | 3 | 100 | 39.77% | 60.50% | 38.78% | 56.50% | 3.30% | 152 | 190 | 2.999941072080077e+18 |
| W2 | 4 | 50 | 32.39% | 31.00% | 35.37% | 61.00% | 2.20% | 152 | 255 | 2.994339987180749e+18 |
| W2 | 4 | 75 | 31.42% | 35.00% | 31.97% | 56.50% | 2.20% | 137 | 206 | 2.997140529630413e+18 |
| W2 | 4 | 100 | 33.35% | 36.50% | 31.29% | 64.50% | 1.10% | 151 | 245 | 2.999941072080077e+18 |
| A-s42 | 3 | 50 | 29.59% | 28.00% | 29.25% | 60.00% | 1.10% | 160 | 279 | 2.994339987180749e+18 |
| A-s42 | 3 | 75 | 27.01% | 21.00% | 29.93% | 56.00% | 1.10% | 87 | 133 | 2.997140529630413e+18 |
| A-s42 | 3 | 100 | 31.58% | 32.50% | 30.61% | 61.00% | 2.20% | 106 | 137 | 2.999941072080077e+18 |
| A-s42 | 4 | 50 | 24.50% | 10.50% | 27.21% | 57.00% | 3.30% | 34 | 50 | 2.994339987180749e+18 |
| A-s42 | 4 | 75 | 22.16% | 12.50% | 26.53% | 48.50% | 1.10% | 44 | 66 | 2.997140529630413e+18 |
| A-s42 | 4 | 100 | 25.96% | 15.50% | 29.25% | 58.00% | 1.10% | 48 | 71 | 2.999941072080077e+18 |
| B-s42 | 3 | 50 | 32.78% | 43.00% | 29.93% | 56.00% | 2.20% | 151 | 275 | 2.994339987180749e+18 |
| B-s42 | 3 | 75 | 33.52% | 45.00% | 31.97% | 56.00% | 1.10% | 165 | 258 | 2.997140529630413e+18 |
| B-s42 | 3 | 100 | 38.12% | 59.00% | 28.57% | 60.50% | 4.40% | 170 | 247 | 2.999941072080077e+18 |
| B-s42 | 4 | 50 | 34.35% | 48.00% | 30.61% | 55.50% | 3.30% | 169 | 251 | 2.994339987180749e+18 |
| B-s42 | 4 | 75 | 35.08% | 51.50% | 33.33% | 55.50% | 0.00% | 149 | 210 | 2.997140529630413e+18 |
| B-s42 | 4 | 100 | 36.16% | 48.00% | 33.33% | 60.00% | 3.30% | 152 | 222 | 2.999941072080077e+18 |

## Paired effects against W2

The item interval uses 20,000 stratified paired draws with each resampled ID shared across all seed pairs. The SFT-seed interval uses the three paired per-seed changes and a t interval with two degrees of freedom. Both intervals condition on the base checkpoints.

| Arm | Endpoint | Metric | Δ (pp) | Item 95% CI (pp) | SFT-seed 95% CI (pp) |
|---|---|---|---:|---|---|
| A-s42 | Tail 75 (primary) | Official | -9.34 | [-11.63, -7.06] | [-16.40, -2.28] |
| A-s42 | Tail 75 (primary) | Arithmetic | -24.33 | [-29.83, -19.00] | [-67.76, +19.09] |
| A-s42 | Tail 75 (primary) | GSM8K Easy | -7.03 | [-11.79, -2.27] | [-11.91, -2.15] |
| A-s42 | Tail 75 (primary) | Python Math | -2.33 | [-7.00, +2.33] | [-19.29, +14.62] |
| A-s42 | Tail 75 (primary) | MBPP Easy | -3.66 | [-6.59, -0.73] | [-5.24, -2.09] |
| A-s42 | Tail 50 | Official | -6.19 | [-8.31, -4.12] | [-18.07, +5.68] |
| A-s42 | Tail 50 | Arithmetic | -19.50 | [-24.33, -14.67] | [-59.88, +20.88] |
| A-s42 | Tail 50 | GSM8K Easy | -1.81 | [-6.35, +2.95] | [-8.85, +5.22] |
| A-s42 | Tail 50 | Python Math | -0.17 | [-4.33, +4.00] | [-7.01, +6.67] |
| A-s42 | Tail 50 | MBPP Easy | -3.30 | [-6.23, -0.73] | [-10.52, +3.93] |
| A-s42 | Tail 100 | Official | -7.31 | [-9.60, -5.06] | [-15.34, +0.71] |
| A-s42 | Tail 100 | Arithmetic | -21.00 | [-26.67, -15.33] | [-54.81, +12.81] |
| A-s42 | Tail 100 | GSM8K Easy | -2.95 | [-7.71, +1.81] | [-14.45, +8.55] |
| A-s42 | Tail 100 | Python Math | -2.00 | [-6.67, +2.83] | [-14.23, +10.23] |
| A-s42 | Tail 100 | MBPP Easy | -3.30 | [-5.86, -1.10] | [-6.03, -0.57] |
| B-s42 | Tail 75 (primary) | Official | -8.24 | [-10.45, -6.04] | [-15.17, -1.31] |
| B-s42 | Tail 75 (primary) | Arithmetic | -21.83 | [-26.83, -16.83] | [-57.32, +13.65] |
| B-s42 | Tail 75 (primary) | GSM8K Easy | -5.44 | [-10.66, -0.45] | [-10.51, -0.37] |
| B-s42 | Tail 75 (primary) | Python Math | -3.50 | [-8.17, +1.17] | [-21.80, +14.80] |
| B-s42 | Tail 75 (primary) | MBPP Easy | -2.20 | [-4.76, +0.00] | [-4.93, +0.53] |
| B-s42 | Tail 50 | Official | -6.73 | [-8.97, -4.50] | [-13.99, +0.54] |
| B-s42 | Tail 50 | Arithmetic | -19.17 | [-24.33, -14.00] | [-61.44, +23.11] |
| B-s42 | Tail 50 | GSM8K Easy | -4.08 | [-9.30, +1.13] | [-10.84, +2.68] |
| B-s42 | Tail 50 | Python Math | -1.83 | [-6.33, +2.50] | [-21.56, +17.90] |
| B-s42 | Tail 50 | MBPP Easy | -1.83 | [-4.40, +0.73] | [-4.98, +1.32] |
| B-s42 | Tail 100 | Official | -7.66 | [-9.80, -5.52] | [-21.81, +6.50] |
| B-s42 | Tail 100 | Arithmetic | -23.83 | [-28.83, -18.67] | [-111.94, +64.28] |
| B-s42 | Tail 100 | GSM8K Easy | -5.90 | [-11.11, -0.68] | [-22.13, +10.34] |
| B-s42 | Tail 100 | Python Math | +1.67 | [-2.50, +5.83] | [-10.59, +13.92] |
| B-s42 | Tail 100 | MBPP Easy | -2.56 | [-4.40, -0.73] | [-8.25, +3.12] |

Within W18, B minus A at tail 75 was +1.10 pp (paired item 95% CI [-1.05, +3.27], paired SFT-seed 95% CI [-9.02, +11.21]).

### Original five-seed, three-tail replication gate

The launch gate required at least +3 pp over historical W2 and a positive lower item-interval bound. This sensitivity endpoint pools 15 evaluations per arm and retains the original gate definition.

| Arm | Mean official | Δ vs historical W2 (pp) | Item 95% CI (pp) | SFT-seed 95% CI (pp) | Gate |
|---|---:|---:|---|---|---|
| W2 | 37.71% | — | — | — | — |
| A-s42 | 29.33% | -8.38 | [-9.71, -7.05] | [-11.86, -4.89] | Below threshold |
| B-s42 | 32.66% | -5.05 | [-6.33, -3.76] | [-11.48, +1.37] | Below threshold |

## Common held-out base BPB

| Arm | FineWeb | FineMath | CodeParrot |
|---|---:|---:|---:|
| W2 | 1.029535 | 0.681865 | 0.443802 |
| A-s42 | 1.069665 | 0.724317 | 1.947521 |
| B-s42 | 1.053910 | 0.709764 | 0.523338 |

## MBPP Easy error classes

The Jed diagnostic for W18 error classes is pending. Official MBPP Easy pass rates appear in the validation tables. [Jed diagnostic receipt](evidence/jed-errors.psv) · [Historical W2 error audit](evidence/w2-mbpp-errors.json)

## Reproduction

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-code-select-ctx_407bd4bf4c9a/runner/collect.sh'
```

The study README records how to rebuild the Jed diagnostic receipt.
