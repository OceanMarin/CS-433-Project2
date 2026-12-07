# CS-433 pretraining cooldown ablation

This comparison measures the effect of shorter pretraining cooldowns for FineWeb and a pre-packing token mixture of 20% FineWeb, 40% FineMath-4+, and 40% CodeParrot-clean. Each new model uses 2,457 d12 pretraining updates at `--warmdown-ratio=0.25` and is compared with its archived `0.65` counterpart. Hägele et al. motivate studying constant learning rates with cooldowns. The 25% fraction is the test point selected for this ablation. [Hägele et al., arXiv:2405.18392](https://arxiv.org/abs/2405.18392)

At 2,457 updates, `round(warmdown_ratio * num_iterations)` gives 614 cooldown updates for the treatment and 1,597 for the controls. The boundaries in the schedule code are at update indices 1,843 and 860 respectively. The flag moves the start of both linear learning-rate decay and the Muon momentum ramp from 0.97 to 0.90. The 40-update learning-rate warmup, terminal learning-rate fraction of 0.05 and separate weight-decay schedule are common. The effect measures this coupled schedule change.

Both mixtures use the same course source checkout, tokenizer, official solver, batch of 512 sequences, per-device batch of 32, context of 1,024, four L40S GPUs and training seed of 42 as their respective controls. The fixed diagnostic uses 147 SFT updates and `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`. It warm-starts from the four corresponding base optimizer shards and follows the historical policy for resetting and scheduling learning rates. The inherited embedding, unembedding and matrix rates are `0.3`, `0.008` and `0.02`, with SFT's fixed initial multiplier of 0.8. Differences after SFT can flow through both base weights and inherited optimizer state.

The primary score uses all 638 public validation tasks with the same official greedy configuration before and after SFT. The FineWeb loss replay uses the shared held-out split and 10,485,760 token positions for each of the eight evaluated checkpoints, with 80 batches per rank. The two archived base losses are replayed and checked against the historical readings. The historical SFT checkpoints receive the same FineWeb loss replay as the two new SFT checkpoints. BPB uses aggregate target nats divided by bytes and `log(2)`, with special tokens excluded.

## Kuma execution

Stage these files in `/scratch/bche/cs433-pretraining-cooldown-a5c7c4a/runner` and run `bash submit.sh` there. The runner creates the work index `/work/cs-433/team_test/bche/pretraining-cooldown-a5c7c4a`, verifies the historical control receipts, effective arguments, cache manifests and artifact checksums, then schedules one four-L40S task per treatment. It records the accepted array ID in `train-job-id`. The `--test-only` ID in the preflight output is a scheduling estimate.

`run.sh` reads the existing corpus and tokenizer via symlinks and uses separate checkpoint, cache, result and log paths. It records training-stage completion markers and allows completed stages to be reused inside a matching four-GPU allocation. Task 0 is FineWeb and task 1 is 20/40/40. Run `bash collect.sh` after successful completion to verify the new checkpoints and optimizer shards, capture the Slurm and SFT optimizer receipts and generate `RESULTS.md`, `comparison.json` and `results.sha256`.

After the original array exits with both training stages and base official evaluations present, `bash resume-evaluation.sh` can submit the incomplete evaluations alone. It records the accepted array ID in `evaluation-job-id` and requires the existing training-stage markers in each task.

The matched historical training controls are `5184157_147` for FineWeb and `5221211_1` for 20/40/40. The FineWeb base official score comes from the replay `5221211_2`. They are read through the existing pretraining-mixture artifact tree and its checkpoint archives. `preflight.json` records the verified metadata and dataset identities. The preflight compares recorded content fingerprints and on-disk file sizes for corpus outputs, and independently hashes the tokenizer and evaluation-suite files.

## Analysis

Report the 0.25-minus-0.65 difference within each mixture. The interaction is the cooldown difference for 20/40/40 minus the cooldown difference for FineWeb. The official intervals resample the same item outcomes across all four cells within each equally weighted subset. The BPB intervals resample the same blocks of the packed FineWeb stream across cells, using the ratio of total nats to total bytes in each replicate. Because the loader can cycle the held-out documents within the replay, those intervals measure variation across the observed stream. Both interval types are conditional on one trained checkpoint per cell.

The archive contains the new base and SFT weight files, all four optimizer shards per stage, official scores and predictions, shared BPB measurements and training FLOP ledgers. The ledger accounts for model training compute. The Slurm receipt provides allocations and elapsed times.
