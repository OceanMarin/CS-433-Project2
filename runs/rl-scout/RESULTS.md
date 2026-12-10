# W14 d14 RL scouting

**SCOUTING ONLY.** All evaluated RL checkpoints exceed the strict 3e18 training FLOP cap. These checkpoints are ineligible for team submission.

Kuma data-preparation job `5234942` runs the fixed `scripts.prepare_data --rl`. The L40S array `5234944` assigns each combination of arms a–d and SFT seeds 1, 2 and 42 one job, with arms varying fastest. Verified evaluation set receipts available for 4/12 combinations. Starting lineage compute was 2.997140529630413e18 FLOPs per seed.

| Scope | Task | Arm | SFT seed | Slurm state | Exit code | Elapsed | Node |
|---|---|---|---:|---|---|---|---|
| SCOUTING ONLY | 5234944_0 | a | 1 | COMPLETED | 0:0 | 00:34:18 | kl012 |
| SCOUTING ONLY | 5234944_1 | b | 1 | COMPLETED | 0:0 | 01:13:24 | kl012 |
| SCOUTING ONLY | 5234944_2 | c | 1 | COMPLETED | 0:0 | 01:42:48 | kl015 |
| SCOUTING ONLY | 5234944_3 | d | 1 | RUNNING | 0:0 | 01:45:45 | kl008 |
| SCOUTING ONLY | 5234944_4 | a | 2 | COMPLETED | 0:0 | 00:33:19 | kl012 |
| SCOUTING ONLY | 5234944_5 | b | 2 | RUNNING | 0:0 | 00:34:22 | kl012 |
| SCOUTING ONLY | 5234944_6 | c | 2 | RUNNING | 0:0 | 00:30:21 | kl006 |
| SCOUTING ONLY | 5234944_7 | d | 2 | RUNNING | 0:0 | 00:02:09 | kl012 |
| SCOUTING ONLY | 5234944_8 | a | 42 | PENDING | — | — | — |
| SCOUTING ONLY | 5234944_9 | b | 42 | PENDING | — | — | — |
| SCOUTING ONLY | 5234944_10 | c | 42 | PENDING | — | — | — |
| SCOUTING ONLY | 5234944_11 | d | 42 | PENDING | — | — | — |

The fixed preparation pipeline produced these training rows after filtering and decontamination: gsm8k 7,098, tinygsm 50,000, mbpp 420. Checkpoint ledgers are checked against those manifest fingerprints. The released validation suite is reserved for official evaluation and the fixed preparation pipeline's contamination check.

Per-item predictions and calculator diagnostics are in `/scratch/bche/cs433-rl-scout-f9839b8/results`. Saved RL checkpoint ledgers are in `/scratch/bche/cs433-rl-scout-f9839b8/arms/*/nanochat/chatrl_checkpoints`. The evaluator is `scripts.evaluate` with the unchanged official solver configuration. The same diagnostics wrapper counts calculator spans in the official evaluator's generated sequences for both SFT and RL.

## Official full-suite scores and calculator calls

Scores use the official solver on all 638 items. Arithmetic counts give total completed calculator call spans, number of items with at least one call out of 200, and returned calculator output spans. Per-token cost divides the checkpoint's full RL ledger cost by actual math plus code tokens, including prompts.

| Scope | Arm | SFT seed | Stage | Step | Score | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Calls | Items with calls | Returned | Math tokens | Code tokens | C_RL | FLOPs / RL token |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference | SFT | 1 | Start | 75 | 40.30% | 56.50% | 34.69% | 64.50% | 5.49% | 218 | 163 | 218 | 0 | 0 | 0 | — |
| Reference | SFT | 2 | Start | 75 | 38.39% | 55.50% | 32.65% | 61.00% | 4.40% | 182 | 151 | 182 | 0 | 0 | 0 | — |
| Reference | SFT | 42 | Start | 75 | 39.98% | 53.50% | 37.41% | 63.50% | 5.49% | 199 | 162 | 199 | 0 | 0 | 0 | — |
| SCOUTING ONLY | a | 1 | ~25% | 120 | 41.25% | 59.50% | 34.69% | 67.50% | 3.30% | 198 | 159 | 198 | 5,632,926 | 0 | 8.347356e+15 | 1.481886e+09 |
| SCOUTING ONLY | a | 1 | ~50% | 240 | 42.13% | 61.50% | 36.73% | 67.00% | 3.30% | 197 | 160 | 197 | 11,175,695 | 0 | 1.653884e+16 | 1.479894e+09 |
| SCOUTING ONLY | a | 1 | ~75% | 300 | 41.17% | 60.50% | 35.37% | 65.50% | 3.30% | 199 | 159 | 199 | 13,904,771 | 0 | 2.057766e+16 | 1.479899e+09 |
| SCOUTING ONLY | a | 1 | Final | 435 | 41.54% | 62.50% | 35.37% | 65.00% | 3.30% | 194 | 159 | 194 | 20,026,272 | 0 | 2.962846e+16 | 1.479479e+09 |
| SCOUTING ONLY | a | 2 | ~25% | 120 | 41.01% | 56.50% | 40.14% | 63.00% | 4.40% | 177 | 156 | 177 | 5,626,471 | 0 | 8.326497e+15 | 1.479879e+09 |
| SCOUTING ONLY | a | 2 | ~50% | 240 | 40.30% | 58.00% | 37.41% | 62.50% | 3.30% | 191 | 163 | 191 | 11,172,168 | 0 | 1.652274e+16 | 1.478920e+09 |
| SCOUTING ONLY | a | 2 | ~75% | 300 | 39.25% | 56.50% | 34.69% | 62.50% | 3.30% | 191 | 161 | 191 | 13,906,716 | 0 | 2.057032e+16 | 1.479165e+09 |
| SCOUTING ONLY | a | 2 | Final | 434 | 38.86% | 56.50% | 32.65% | 63.00% | 3.30% | 188 | 161 | 188 | 20,007,438 | 0 | 2.959974e+16 | 1.479437e+09 |
| SCOUTING ONLY | b | 1 | ~25% | 120 | 42.67% | 64.50% | 35.37% | 67.50% | 3.30% | 218 | 169 | 218 | 0 | 6,027,012 | 9.030629e+15 | 1.498359e+09 |
| SCOUTING ONLY | b | 1 | ~50% | 180 | 42.51% | 66.00% | 33.33% | 68.50% | 2.20% | 224 | 177 | 224 | 0 | 8,992,535 | 1.344615e+16 | 1.495257e+09 |
| SCOUTING ONLY | b | 1 | ~75% | 300 | 42.97% | 66.50% | 34.69% | 68.50% | 2.20% | 223 | 177 | 223 | 0 | 14,889,095 | 2.223263e+16 | 1.493216e+09 |
| SCOUTING ONLY | b | 1 | Final | 404 | 43.52% | 67.50% | 35.37% | 69.00% | 2.20% | 221 | 176 | 221 | 0 | 20,006,407 | 2.984831e+16 | 1.491938e+09 |
| SCOUTING ONLY | c | 1 | ~25% | 240 | 42.61% | 60.50% | 40.14% | 66.50% | 3.30% | 188 | 153 | 188 | 5,791,191 | 5,808,531 | 1.725501e+16 | 1.487537e+09 |
| SCOUTING ONLY | c | 1 | ~50% | 360 | 41.59% | 62.00% | 36.05% | 65.00% | 3.30% | 182 | 150 | 182 | 8,617,729 | 8,636,680 | 2.565117e+16 | 1.486645e+09 |
| SCOUTING ONLY | c | 1 | ~75% | 600 | 41.59% | 60.50% | 36.05% | 66.50% | 3.30% | 187 | 153 | 187 | 14,335,440 | 14,303,231 | 4.251810e+16 | 1.484640e+09 |
| SCOUTING ONLY | c | 1 | Final | 844 | 42.00% | 59.50% | 38.10% | 66.00% | 4.40% | 185 | 152 | 185 | 20,039,132 | 20,021,278 | 5.941250e+16 | 1.483073e+09 |

## Paired differences against the three starting checkpoints

The 95% item intervals use the Final SFT method's 20,000 stratified resamples, with shared sampled IDs across seeds and equal weight per subset. The 95% seed intervals use paired t intervals with two degrees of freedom. The intermediate estimates describe matched approximate budget fractions across seeds. Differences are in percentage points.

| Scope | Arm | Stage | Mean score | Seed 1 | Seed 2 | Seed 42 | Mean Δ | Item 95% CI | Seed 95% CI |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| SCOUTING ONLY | a | ~25% | Pending (2/3) | — | — | — | — | — | — |
| SCOUTING ONLY | a | ~50% | Pending (2/3) | — | — | — | — | — | — |
| SCOUTING ONLY | a | ~75% | Pending (2/3) | — | — | — | — | — | — |
| SCOUTING ONLY | a | Final | Pending (2/3) | — | — | — | — | — | — |
| SCOUTING ONLY | b | ~25% | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | b | ~50% | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | b | ~75% | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | b | Final | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | c | ~25% | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | c | ~50% | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | c | ~75% | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | c | Final | Pending (1/3) | — | — | — | — | — | — |
| SCOUTING ONLY | d | ~25% | Pending (0/3) | — | — | — | — | — | — |
| SCOUTING ONLY | d | ~50% | Pending (0/3) | — | — | — | — | — | — |
| SCOUTING ONLY | d | ~75% | Pending (0/3) | — | — | — | — | — | — |
| SCOUTING ONLY | d | Final | Pending (0/3) | — | — | — | — | — | — |

### Mean subset differences

Each cell is the three-seed mean subset accuracy difference against the matched starting checkpoint, in percentage points. The last column is the three-seed mean change in the number of Arithmetic items with at least one calculator call.

| Scope | Arm | Stage | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ items with calls |
|---|---|---|---:|---:|---:|---:|---:|

## RL cost per token at d14

`estimate_flops()` for d14 is 1,139,543,640 FLOPs per training token, so the planner's `COST_PER_TOKEN = 1.35` predicts 1.5384e+09 FLOPs per RL token. The table divides each evaluated checkpoint's ledger C_RL by its actual RL tokens and by `estimate_flops()`.

| Scope | Arm | Checkpoints | Measured C_RL / (RL tokens × estimate_flops) | FLOPs / RL token |
|---|---|---:|---|---|
| SCOUTING ONLY | a | 8 | 1.2978–1.3004 | 1.4789e+09–1.4819e+09 |
| SCOUTING ONLY | b | 4 | 1.3092–1.3149 | 1.4919e+09–1.4984e+09 |
| SCOUTING ONLY | c | 4 | 1.3015–1.3054 | 1.4831e+09–1.4875e+09 |

## Pretraining reduction for a strict-budget rebuild

The d14 budget planner uses 1,139,543,640 FLOPs per training position and 1,538,383,914.0 estimated FLOPs per RL token. Each of the 4,737 historical pretraining steps cost 597,449,055,928,320 FLOPs. The two SFT stages total 1,491 updates at 98,304 positions per update. The planner's `--sft-batch-size 96` expresses that position count at its 1,024-token context length. The measured column uses the largest final RL ledger cost across the three seeds.

| Scope | Arm | Math tokens | Code tokens | Planned C_RL | Planned steps cut | Planned steps remaining | Largest measured C_RL | Steps cut at measured cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SCOUTING ONLY | a | 20,000,000 | 0 | 3.076768e+16 | 47 | 4690 | Pending | Pending |
| SCOUTING ONLY | b | 0 | 20,000,000 | 3.076768e+16 | 47 | 4690 | Pending | Pending |
| SCOUTING ONLY | c | 20,000,000 | 20,000,000 | 6.153536e+16 | 99 | 4638 | Pending | Pending |
| SCOUTING ONLY | d | 60,000,000 | 60,000,000 | 1.846061e+17 | 305 | 4432 | Pending | Pending |
