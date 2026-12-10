# W23 d14 pretraining weight averaging

**At the prespecified tail-75 endpoint, BPB-selected weight averaging (`mean600`) matched its raw endpoint: 32.25% vs 32.20% (+0.05 pp, paired item 95% CI [−2.21, +2.30], paired SFT-seed 95% CI [−13.73, +13.82]).** Both single-GPU arms trailed the archived four-rank W2 reference (39.55%) by 7.31–7.35 pp, consistent with W22 rebuild/layout variance. At tails 50 and 100, `mean600` led `raw` by +2.25 pp (item [+0.04, +4.39]) and +2.28 pp (item [+0.08, +4.51]). Max lineage FLOPs is 2.999941072080077e18 (within 3e18).

## Design

The run uses the W2 20/40/40 FineWeb/FineMath/CodeParrot corpus, fixed tokenizer, seed 42, full attention, a global batch of 512 sequences of length 1,024, and 4,737 updates. It keeps linear warmdown over the last 25% of training and a final LR fraction of 0.05. One L40S processes the same effective batch with 16 accumulation microbatches of 32 sequences. The original W2 run used four ranks and four microbatches per rank, so the exact packed token stream and floating-point reduction order can differ. All W23 candidates share the same realized training trajectory. W2 supplies an archived reference.

| Checkpoint | Snapshot rule |
|---|---|
| `raw` | Native weights after update 4,737 |
| `mean200` | Equal weight on nine snapshots at 25-update intervals from 4,537 through 4,737 |
| `mean600` | Equal weight on 25 snapshots at 25-update intervals from 4,137 through 4,737 |
| `exp100` | The same 25 snapshots weighted by `2^(-(4737-step)/100)` and normalized |

Averaging late snapshots may damp variation from individual optimizer updates while retaining the features learned near the end of pretraining. The spans test how much trajectory history can be included before earlier weights dilute the endpoint. Exponential weighting gives the older snapshots less influence. The adapter accumulates detached snapshots in FP32 on CPU and saves averaged weights in the original parameter dtypes, with the native checkpoint layout and the same training ledger. The study uses one decay schedule to test averaging against its same-run raw endpoint with one pretraining allocation.

All four W23 checkpoints and the archived W2 base use identical finite held-out windows within each pretraining source. The screen selects the average with the lowest `0.2 × FineWeb BPB + 0.4 × FineMath BPB + 0.4 × CodeParrot BPB`, with ties resolved by the table order. It sends one average to SFT even if raw has lower BPB, since earlier d14 runs showed that small BPB differences can give a different ranking from official validation.

The single-rank trainer saves a resumable checkpoint every 1,000 updates. Each completed checkpoint includes the document buffer, mixture token counts, and per-source file, row-group, epoch, and tokenizer-batch cursor from immediately before the prefetched batch. A restart loads the native model and optimizer and reconstructs that batch from the saved packing state. The latest restart point is update 4,000, before the first averaging snapshot at 4,137, so a restart recomputes the entire averaging window.

Each downstream base uses a fresh optimizer for both SFT stages and seeds **1, 2, 42**. The parent runs 1,416 updates on the 2,220-update schedule, initially at LR fraction 0.8, with `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The tail runs 100 updates on the 150-update schedule, initially at LR fraction 0.4, with `gsm8k:16,mbpp:8,tinygsm:0.125`. The official evaluator scores all 638 validation items at tail updates 50, 75, and 100. The report gives matched means, paired stratified item-bootstrap intervals and paired SFT-seed t intervals. Validation-selected peaks are reported separately from the prespecified tail-75 contrast. SFT seed intervals condition on this single pretraining trajectory, and the cold rebuild measured residual SFT variability even at a fixed seed.

## Preflight and submissions

The CPU preflight passed on Kuma. It verified the W2 model SHA-256, catalog fingerprints, tokenizer, validation files, protected course sources, final SFT wrappers, and historical checkpoint lineage. All three CPU averaging smoke checkpoints loaded in native training mode and recovered the expected test weights and ledger. The CPU packing check compared native, uninterrupted adapted, and resumed input and target tensors using the W2 corpus. The reporting code independently recovered the archived W2 means of **38.04%, 39.55%, and 38.31%** at tail 50, 75, and 100. The CPU BPB preparation produced 1,320,960 FineWeb, 3,118,080 FineMath, and 9,346,048 CodeParrot target positions per checkpoint.

| Stage | Slurm ID | State | Limits |
|---|---:|---|---|
| Pretraining and BPB screen | `5236622` | COMPLETED (`0:0`, 06:43:43) | One L40S, 16 h |
| Final-recipe SFT and official evaluation | `5236624` (`0–5`) | COMPLETED (`0:0`, 31–35 min each) | Six tasks, one L40S each, 75 min each, up to three concurrent |

Expected active runtime is roughly eight to thirteen hours for the single-GPU pretraining and BPB stage, then roughly one to two hours for SFT if three GPUs are available throughout. At the receipt check Slurm estimated a 16:16 CET base start on 8 Dec, which would put completion around 01:00–07:30 CET on 9 Dec if the SFT tasks start promptly. The four-GPU academic QoS cap is shared with the other studies, so queue time remains uncertain. The first submission check rejected 48 GB of host RAM with eight cores, and the accepted requests use 40 GB.

## Reproduction

The scratch root is `/scratch/bche/cs433-pretrain-weight-avg-24da165-w23`. The training checkout is `9796ab994331a7eabc27792091aedb5c76e2dd2d`. The runner reuses the frozen W2 inputs and the checksum-verified final SFT trainer and evaluator. The expected ledger is `2,830,116,177,932,451,840` FLOPs for pretraining and `2,999,941,072,080,076,800` FLOPs through tail 100.

On Kuma, `runner/prepare.sh` fingerprints the inputs, verifies the historical SFT lineage, compiles the adapter, and exercises all three average exports through the native checkpoint loader on CPU. `runner/submit.sh` validates and submits the base job and its dependent SFT array. The array maps tasks 0–2 to raw and tasks 3–5 to the selected average, with seeds 1, 2 and 42 in each group.

After an interruption, once both jobs are terminal, archive their `train-job-id` and `sft-job-id` receipts under distinct names and run `runner/submit.sh` again from the same deployment. The pretraining runner selects the latest complete packing sidecar, or starts at update zero if the job stopped before its first checkpoint. A verified base receipt lets retries continue at the BPB stage.

```sh
ssh kuma 'bash /scratch/bche/cs433-pretrain-weight-avg-24da165-w23/runner/collect.sh'
```

Collection verifies completed evaluation receipts and prints the report. It also saves `results.md` and both Slurm accounting receipts in the study scratch root.

## Results

### Held-out pretraining bits per byte

`mean600` achieved the lowest weighted BPB among the three averages (`0.97722994`) and was selected for SFT alongside `raw`.

| Base | FineWeb | FineMath | CodeParrot | Weighted |
|---|---:|---:|---:|---:|
| `raw` | 1.21454479 | 0.97272211 | 0.87407998 | 0.98162979 |
| `mean200` | 1.21493784 | 0.97268427 | 0.87327145 | 0.98136986 |
| `mean600` | 1.21301983 | 0.96885520 | 0.86770974 | 0.97722994 |
| `exp100` | 1.21376575 | 0.97110222 | 0.87232612 | 0.98012449 |
| `w2` | 1.20858911 | 0.96746174 | 0.86926761 | 0.97640956 |

### Official validation (three-seed means, seeds 1, 2, 42)

| Base | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 50 | 30.94% | 25.83% | 31.52% | 62.00% | 4.40% | 2.994339987180749e+18 |
| `raw` | **75** | **32.20%** | 31.33% | 30.84% | 61.50% | 5.13% | 2.997140529630413e+18 |
| `raw` | 100 | 30.54% | 24.67% | 30.39% | 62.33% | 4.76% | 2.999941072080077e+18 |
| `mean600` | 50 | 33.19% | 35.00% | 34.01% | 59.33% | 4.40% | 2.994339987180749e+18 |
| `mean600` | **75** | **32.25%** | 34.50% | 32.20% | 57.17% | 5.13% | 2.997140529630413e+18 |
| `mean600` | 100 | 32.82% | 27.67% | 33.79% | 62.50% | 7.33% | 2.999941072080077e+18 |
| `w2` (archived) | 75 | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% | 2.997140529630413e+18 |

### Paired changes in percentage points

| Contrast | Tail | Official Δ | Item 95% CI | Seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `mean600 − raw` | 50 | +2.25 | [+0.04, +4.39] | [-6.49, +10.98] | +9.17 | +2.49 | -2.67 | +0.00 |
| `mean600 − raw` | **75** | **+0.05** | [-2.21, +2.30] | [-13.73, +13.82] | +3.17 | +1.36 | -4.33 | +0.00 |
| `mean600 − raw` | 100 | +2.28 | [+0.08, +4.51] | [-4.23, +8.80] | +3.00 | +3.40 | +0.17 | +2.56 |
| `mean600 − w2` | 75 | -7.31 | [-9.49, -5.11] | [-19.84, +5.23] | -20.67 | -2.72 | -5.83 | +0.00 |
| `raw − w2` | 75 | -7.35 | [-9.62, -5.08] | [-16.91, +2.20] | -23.83 | -4.08 | -1.50 | +0.00 |

### Validation-selected peaks

- `raw`: best three-seed tail mean 32.20% (tail 75); best individual checkpoint 36.51% (seed 42, tail 75).
- `mean600`: best three-seed tail mean 33.19% (tail 50); best individual checkpoint 36.71% (seed 2, tail 75).
- `w2`: best three-seed tail mean 39.55% (tail 75); best individual checkpoint 41.28% (seed 2, tail 50).
