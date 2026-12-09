# W23 d14 pretraining weight averaging

**Pending.** W23 compares three late weight averages with the raw endpoint of one W2-recipe d14 run. The archived W2 reference averaged **39.55%** over three SFT seeds at tail 75. W23's prespecified downstream contrast is its BPB-selected average versus its own raw checkpoint at tail 75.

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

| Stage | Slurm ID | State at 15:20 CET on 8 Dec 2026 | Limits |
|---|---:|---|---|
| Pretraining and BPB screen | `5236622` | Pending, Priority | One L40S, 16 h |
| Final-recipe SFT and official evaluation | `5236624` | Pending, `afterok:5236622` | Six tasks, one L40S each, 75 min each, up to three concurrent |

Expected active runtime is roughly eight to thirteen hours for the single-GPU pretraining and BPB stage, then roughly one to two hours for SFT if three GPUs are available throughout. At the receipt check Slurm estimated a 16:16 CET base start on 8 Dec, which would put completion around 01:00–07:30 CET on 9 Dec if the SFT tasks start promptly. The four-GPU academic QoS cap is shared with the other studies, so queue time remains uncertain. The first submission check rejected 48 GB of host RAM with eight cores, and the accepted requests use 40 GB.

## Reproduction

The scratch root is `/scratch/bche/cs433-pretrain-weight-avg-24da165-w23`. The training checkout is `9796ab994331a7eabc27792091aedb5c76e2dd2d`. The runner reuses the frozen W2 inputs and the checksum-verified final SFT trainer and evaluator. The expected ledger is `2,830,116,177,932,451,840` FLOPs for pretraining and `2,999,941,072,080,076,800` FLOPs through tail 100.

On Kuma, `runner/prepare.sh` fingerprints the inputs, verifies the historical SFT lineage, compiles the adapter, and exercises all three average exports through the native checkpoint loader on CPU. `runner/submit.sh` validates and submits the base job and its dependent SFT array. The array maps tasks 0–2 to raw and tasks 3–5 to the selected average, with seeds 1, 2 and 42 in each group.

After an interruption, once both jobs are terminal, archive their `train-job-id` and `sft-job-id` receipts under distinct names and run `runner/submit.sh` again from the same deployment. The pretraining runner selects the latest complete packing sidecar, or starts at update zero if the job stopped before its first checkpoint. A verified base receipt lets retries continue at the BPB stage.

```sh
ssh kuma 'bash /scratch/bche/cs433-pretrain-weight-avg-24da165-w23/runner/collect.sh'
```

Collection verifies completed evaluation receipts and prints the report. It also saves `results.md` and both Slurm accounting receipts in the study scratch root.

## Pending results

BPB screening, all six W23 SFT lineages, and the paired official comparisons are pending.
