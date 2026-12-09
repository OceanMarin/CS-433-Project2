# Full-budget 20/40/40 pretraining and sl192

Both Kuma arms completed pretraining, Marin sl192 SFT, and the official evaluation on all 638 public validation items. **Arm B (d14) scored 33.3770% at 2.9276870768787456e18 training FLOPs.** Arm A (d12) scored 29.6663% at 2.896976335106212e18 training FLOPs. The difference was 3.7107 percentage points in this pair of runs.

| Arm | Official score | Arithmetic | GSM8K easy | Python math | MBPP easy |
|---|---:|---:|---:|---:|---:|
| A / d12 | 29.6663% | 18.00% (36/200) | 35.37% (52/147) | 56.50% (113/200) | 8.79% (8/91) |
| B / d14 | **33.3770%** | 27.00% (54/200) | 34.01% (50/147) | 67.00% (134/200) | 5.49% (5/91) |

| Arm | Pretrain FLOPs | SFT FLOPs | Total training FLOPs | Budget used | Slurm elapsed |
|---|---:|---:|---:|---:|---:|
| A / d12 | 2.830716987531854e18 | 6.625934757435802e16 | 2.896976335106212e18 | 96.566% | 02:12:11 |
| B / d14 | 2.830116177932452e18 | 9.757089894629376e16 | 2.9276870768787456e18 | 97.590% | 02:16:43 |

Both SFT loaders stopped after 871 updates and recorded 85,622,784 positions. Both ledgers record zero RL FLOPs. Both evaluations stayed inside the per-item inference allowance on all 638 items.

## Data capacity

The earlier d12 cooldown run (job 5225395_1) first read epoch 2 at update 1,580 for FineMath (5 shards, 521,398 train documents) and update 1,715 for CodeParrot (4 shards, 191,265 train documents). At 524,288 training positions per update and a nominal 40% share, those transitions correspond to roughly 331M and 360M effective positions per pass. These are estimates from the observed training trace. The mixer's raw token proportions apply before the packer crops documents.

| Arm | Pretrain positions | Nominal positions per 40% source | Estimated passes on old FineMath | Estimated passes on old CodeParrot |
|---|---:|---:|---:|---:|
| A / d12 | 3,657,957,376 | 1.463B | 4.42 | 4.07 |
| B / d14 | 2,483,552,256 | 0.993B | 3.00 | 2.76 |

The data config doubles FineMath to 10 shards and CodeParrot to 8 shards under new source names. Both arms share the resulting manifests, fixed FineWeb build and tokenizer, and the existing Marin sl192 SFT builds.

| Source | Train documents | Estimated new BPE tokens with BOS | Estimated token capacity after capping each document at 1,025 | Projected passes, d12 / d14 |
|---|---:|---:|---:|---:|
| FineMath | 1,044,790 | 1.736B | 824M | 2.21 / 1.50 |
| CodeParrot | 381,692 | 1.949B | 359M | 2.04 / 1.38 |

The estimates sample every 32nd training document. The old builds contained an estimated 872M and 939M BPE tokens with BOS, respectively. The pass projection scales the previous run's observed epoch transitions by the measured ratio of new-to-old capped capacity. The d12 trace entered FineMath epochs 2 and 3 at updates 3,154 and 6,316 and CodeParrot epochs 2 and 3 at 3,485 and 6,975. The d14 trace ended in epoch 2 for each source. Both arms ended in FineWeb epoch 1. The log's epoch counter is one-based and increases when the loader starts reading the next pass.

## Compute plan

Both arms use a global batch of 512 sequences at length 1,024, full attention, and warmdown ratio 0.25. Each array task requests four L40S GPUs. The base run saves weights and all four optimizer shards every 1,000 updates and at the final step. SFT uses Marin commit `9796ab994331a7eabc27792091aedb5c76e2dd2d` with one GPU, 32 sequences per microbatch, 16 microbatches per update, sequence length 192, a fresh optimizer and the mixture `gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`. The 1,120-step cap bounds planned SFT FLOPs. The loader can stop earlier.

| Arm | Pretrain steps | FLOPs per position | Planned pretrain FLOPs | SFT FLOPs at cap | Total FLOPs at cap |
|---|---:|---:|---:|---:|---:|
| A / d12 | 6,977 | 773,851,824 | 2.830717e18 | 8.520146e16 | 2.915918e18 |
| B / d14 | 4,737 | 1,139,543,640 | 2.830116e18 | 1.254643e17 | 2.955580e18 |

The d14 step count rounds the target divided by each update's FLOPs from the model planner on Kuma. The SFT ledger charges each training position at the base model's configured context length.

## Jobs and artifacts

Kuma exposes GPU partitions only under the course account. Initial preparation job `5229333` used one MIG slice with CUDA disabled. Jed's `academic` partition accepted a CPU-only replacement, job `42573436`, with 12 CPUs and 40 GB of RAM. The Jed build inputs were copied from Kuma through shared `/work` and verified against the archive and individual file SHA-256 checksums. Kuma job `5229333` was canceled after the Jed replacement started. Its partial corpus is retained separately from the training inputs.

Jed job `42573436` completed in 26m 14s with exit `0:0` on `jst277`. The standard pipeline removed 10 matching FineMath documents and 3,658 exact CodeParrot duplicates. Kuma verified the transferred archive and every included data file, then linked the fixed FineWeb and Marin SFT sources from its existing corpus paths.

The [data receipt](data-evidence/inputs.json) records source fingerprints and tokenizer SHA-256 hashes. The FineMath and CodeParrot fingerprints begin `b28693092798` and `2f2a7185e74a`. The [manifests](data-evidence/manifests/) include source specs, shard identities, pipeline counts and content hashes.

| Job | Node | Start (Zurich) | End (Zurich) | State / exit |
|---|---|---|---|---|
| `5229533_0` | kl002 | Dec 7 21:58:16 | Dec 8 00:10:27 | COMPLETED / 0:0 |
| `5229533_1` | kl005 | Dec 7 22:14:03 | Dec 8 00:30:46 | COMPLETED / 0:0 |

Both jobs allocated four L40S GPUs for pretraining and used 32 sequences per GPU per microbatch. The d14 pretraining peak was 21,295.48 MiB per device, and the startup OOM fallback was unused. The trainer reported 112.11 and 111.85 minutes of pretraining and 10.12 and 14.48 minutes of SFT for d12 and d14, respectively. Slurm elapsed includes startup, checkpoint writes and evaluation.

Artifacts are under `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/` on Kuma.

| Artifact | Path relative to Kuma scratch root above |
|---|---|
| Expanded data and receipt | `corpus/data/{finemath_fullbudget,codeparrot_fullbudget}/`, `inputs.json`, `manifests/` |
| Arm A base weights and optimizer | `d12/nanochat/base_checkpoints/d12/`, seven checkpoints including `model_006977.pt` and 28 optimizer shards |
| Arm B base weights and optimizer | `d14/nanochat/base_checkpoints/d14/`, five checkpoints including `model_004737.pt` and 20 optimizer shards |
| Final SFT weights | `d12/nanochat/chatsft_checkpoints/sl192/model_000871.pt`, `d14/nanochat/chatsft_checkpoints/sl192/model_000871.pt` |
| Run logs | `logs/slurm-5229533_0.log`, `logs/slurm-5229533_1.log` |
| Verified evaluation and analysis | `{d12,d14}/{verified.json,evaluation.json,predictions.jsonl,analysis.txt}` |
| Evidence archive | `evidence.tar.gz`, with digest in `evidence.sha256` |

The worktree includes the [Kuma Slurm receipts](evaluation-evidence/job-receipts.psv), [d12 verification](evaluation-evidence/d12/verified.json), and [d14 verification](evaluation-evidence/d14/verified.json). Each verification records the final checkpoint metadata, inherited compute ledger and official evaluation. The d14 and d12 scores measure public validation performance for this data recipe and one run per model depth.

## Follow-up W2b · matched SFT seeds and held-out BPB

| Base | SFT seed | Official | Arithmetic | GSM8K easy | Python math | MBPP easy |
|---|---:|---:|---:|---:|---:|---:|
| fineweb-d12 | 1 | 22.6471% | 13.0000% | 21.0884% | 56.5000% | 0.0000% |
| fineweb-d12 | 2 | 23.3929% | 5.5000% | 28.5714% | 59.5000% | 0.0000% |
| fineweb-d12 | 42 | 26.7969% | 16.5000% | 24.4898% | 64.0000% | 2.1978% |
| **fineweb-d12** | **Mean** | **24.2790%** | **11.6667%** | **24.7166%** | **60.0000%** | **0.7326%** |
| mixed-d12 | 1 | 27.7578% | 12.5000% | 33.3333% | 63.0000% | 2.1978% |
| mixed-d12 | 2 | 29.9424% | 19.0000% | 31.9728% | 65.5000% | 3.2967% |
| mixed-d12 | 42 | 29.6663% | 18.0000% | 35.3741% | 56.5000% | 8.7912% |
| **mixed-d12** | **Mean** | **29.1222%** | **16.5000%** | **33.5601%** | **61.6667%** | **4.7619%** |
| mixed-d14 | 1 | 29.5878% | 14.0000% | 36.0544% | 65.0000% | 3.2967% |
| mixed-d14 | 2 | 33.9280% | 30.5000% | 40.8163% | 60.0000% | 4.3956% |
| mixed-d14 | 42 | 33.3770% | 27.0000% | 34.0136% | 67.0000% | 5.4945% |
| **mixed-d14** | **Mean** | **32.2976%** | **23.8333%** | **36.9615%** | **64.0000%** | **4.3956%** |

All four new runs used the control's byte-identical adapted trainer and reached update 871.
The d12 runs used 2.896976335106212e18 FLOPs each and the d14 runs used 2.9276870768787456e18 FLOPs each.
Array `5230567` tasks 0–3 ran d12 seeds 1 and 2, then d14 seeds 1 and 2 in array index order. Task 4 ran the BPB evaluation. Each used one L40S. Seed 42 uses the original evaluations.

| Comparison | Metric | Mean delta (pp) | Paired-item 95% interval (pp) | Paired-SFT-seed 95% interval (pp) |
|---|---|---:|---:|---:|
| mixed-d12 − fineweb-d12 | Official | +4.843 | [+2.931, +6.818] | [+0.236, +9.450] |
| mixed-d12 − fineweb-d12 | Arithmetic | +4.833 | [+1.167, +8.500] | [-13.976, +23.643] |
| mixed-d12 − fineweb-d12 | GSM8K easy | +8.844 | [+4.082, +13.832] | [-2.986, +20.673] |
| mixed-d12 − fineweb-d12 | Python math | +1.667 | [-2.167, +5.500] | [-18.064, +21.397] |
| mixed-d12 − fineweb-d12 | MBPP easy | +4.029 | [+1.465, +6.960] | [-1.653, +9.712] |
| mixed-d14 − mixed-d12 | Official | +3.175 | [+1.196, +5.134] | [+0.261, +6.090] |
| mixed-d14 − mixed-d12 | Arithmetic | +7.333 | [+3.167, +11.500] | [-5.595, +20.261] |
| mixed-d14 − mixed-d12 | GSM8K easy | +3.401 | [-1.134, +7.710] | [-9.357, +16.160] |
| mixed-d14 − mixed-d12 | Python math | +2.333 | [-1.667, +6.333] | [-17.553, +22.219] |
| mixed-d14 − mixed-d12 | MBPP easy | -0.366 | [-2.930, +2.564] | [-6.671, +5.938] |
| mixed-d14 − fineweb-d12 | Official | +8.019 | [+5.924, +10.105] | [+2.586, +13.451] |
| mixed-d14 − fineweb-d12 | Arithmetic | +12.167 | [+8.333, +16.000] | [-17.858, +42.191] |
| mixed-d14 − fineweb-d12 | GSM8K easy | +12.245 | [+7.256, +17.460] | [+5.485, +19.004] |
| mixed-d14 − fineweb-d12 | Python math | +4.000 | [-0.667, +8.500] | [-6.167, +14.167] |
| mixed-d14 − fineweb-d12 | MBPP easy | +3.663 | [+1.099, +6.960] | [+2.087, +5.239] |

The paired-item interval uses 20,000 bootstrap samples of item IDs within each subset, holding the three SFT seeds fixed. The paired-SFT-seed interval uses a Student t interval on the three seed-matched differences with the 638 items fixed. Both estimates condition on the one pretrained base per group, and the three-seed intervals depend on the normal approximation for seed differences.

The two d12 bases have equal depth, batch size, steps and pretraining FLOPs. Their mixture and warmdown both differ. FineWeb uses warmdown 0.65, and mixed d12 uses 0.25. This comparison estimates the combined pretraining-recipe difference. The two mixed bases use the same source mixture and warmdown ratio at approximately equal pretraining FLOPs. Their comparison measures the depth and token-allocation tradeoff at that compute budget.

| Held-out source | Scored text positions | Target bytes | FineWeb d12 BPB | Mixed d12 BPB | Mixed d14 BPB |
|---|---:|---:|---:|---:|---:|
| fineweb | 1,318,961 | 5,924,190 | 1.183108 | 1.210565 | 1.208589 |
| finemath_fullbudget | 3,116,081 | 9,799,897 | 1.697649 | 0.971863 | 0.967462 |
| codeparrot_fullbudget | 9,344,049 | 19,308,528 | 1.908181 | 0.865955 | 0.869268 |

Each source uses its canonical pretraining validation split, in stored document order. The recipe prepends BOS to each document and scores contiguous 1,024-target windows from one pass, dropping the short tail. For each source all models share the same windows, tokenizer and byte denominator. The course BPB routine excludes zero-byte special tokens.

The [BPB receipt](seed-study/evidence/heldout-bpb.json) records window SHA-256 and token counts. The [Slurm receipt](seed-study/evidence/job-receipts.psv) and per-run evaluations and analysis are in `seed-study/evidence/` locally and `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/seed-study/` on Kuma.
