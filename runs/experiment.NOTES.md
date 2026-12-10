# W38 selected checkpoint rebuild

The selected checkpoint is `d14-check/d14-20-40-40-s123/w38-stack512-short-s42-t100`. Its official validation score is **48.5981%** across 638 problems, with equal weight on the four subsets. The strict ledger is **2,999,941,072,080,076,800 training FLOPs**, with 58,927,919,923,200 FLOPs of headroom. The lineage is random initialization, pretraining, and two supervised stages.

| Stage | Updates / LR horizon | Context × batch / microbatch | Training FLOPs |
|---|---:|---:|---:|
| d14 base, initialization seed 123 | 4,737 / 4,737 | 1,024 × 512 / 32 per rank, 4 L40S ranks | 2,830,116,177,932,451,840 |
| W38 complete-conversation parent, seed 42 | 1,416 / 1,416 | 512 × 192 / 12, 1 L40S | 158,622,724,348,968,960 |
| W38 standard-packing tail, seed 42 | 100 / 150 | 192 × 512 / 32, 1 L40S | 11,202,169,798,656,000 |

## Data and commands

The [W2 data config](../configs/data/fullbudget-pretrain.json) reconstructs the historical corpus via `scripts.prepare_data`. It selects the catalog's four FineWeb, ten FineMath-4+ and eight CodeParrot-clean shards, together with GSM8K, MBPP, 300,000 TinyGSM training conversations and uncapped MetaMathQA. The historical W2 preparation reused the already built FineWeb and SFT inputs and ran `scripts.prepare_data --only finemath_fullbudget,codeparrot_fullbudget` for the other sources. The rebuild prepares all seven in one invocation. The fixed tokenizer command is `python -m scripts.tok_train`, with its default 2B characters and FineWeb source.

The base was job `5232099_0` on `kl013`. Its [launch script](pretrain-d14-check/run.sh), [seed adapter](pretrain-d14-check/initialize.py) and [checkpoint metadata](../results/pretraining/bases/d14-check/d14-20-40-40-s123/base-meta.json) specify four ranks, d14, full attention, a 20/40/40 FineWeb/FineMath/CodeParrot mixture, matrix LR 0.02, and a 0.25 cooldown. The seed adapter initializes the model using seed 123 inside a forked RNG context after the original seed-42 initialization, then restores the original post-initialization streams. Both the source log and the model-init audit record initial parameter digest `74e647cb72767e5a81bb32b2f2846ba0c4e6db4cd46dd68a71ebf1786f47a74e` on all four ranks.

The parent and tail were job `5244028_11` on `kl006`. The [W38 launcher](sft-redesign/run.sh) invoked `adapter.py deterministic shared/trainer.py -- <wrapper> --seed 42 --load-optimizer 0 --val-every -1` on one rank for each stage. Parent `parent_rows.py` used `selection/512.json` from the W38 preflight, followed by `w5-trainer.py`. Tail used `w5-trainer.py` directly.

- The parent uses `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, LR fraction 0.8, warmdown ratio 0.5, and inherited embedding, unembedding and matrix rates of 0.3, 0.008 and 0.02. The W38 census kept training rows ending in the assistant end token within 513 rendered tokens, including the next-token target. It selected 7,100 GSM8K, 444 MBPP, 298,023 TinyGSM and 231,579 MetaMathQA rows before repetition. The existing [boundary adapter](sft-redesign/boundaries.py) isolates attention, rotary positions and smear inside each conversation. The [rebuild wrapper](submission-best/train_parent.py) reconstructs the indices from prepared catalog data and installs that adapter in the parent process.
- The tail uses `gsm8k:16,mbpp:8,tinygsm:0.125`, LR fraction 0.4, warmdown ratio 0.5, and explicit component LRs 0.3, 0.008 and 0.02. Both stages start a fresh optimizer. The tail retains the 150-update schedule and saves every 25 updates, stopping at 100. The tail uses the standard best-fit packing of the trainer.
- The historical scratch-only `trainer.py` added a physical update cap and logged per-source consumed assistant targets. `w5-trainer.py` supplied the SFT seed. The repository's `scripts/chat_sft.py` now exposes `--stop-after` and `--seed` directly. For seed 42 its compute initialization already sets the historical PyTorch seeds and its train mixture keeps the same order. The historical cap and the repository flag both stop before evaluation and saving at the requested update, preserving the prefetch-based LR progress and one-pass loader stop. The target-count instrumentation only populated diagnostic metadata.
- W38 evaluated saved tails 50, 75 and 100 through a diagnostic wrapper that observed calculator markers after official generation. The rebuild directly invokes `scripts.evaluate` for selected tail 100, followed by `scripts.make_submission --model sft:w38-stack512-short-s42:100`.

The historical Kuma base root is `/scratch/bche/cs433-pretrain-d14-check-e7eaaba/mixed-s123/` and the W38 run root is `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs/s123-stack512-short-s42/`. Their `base.log`, `parent.log`, `tail.log`, `parent/rank-0.json`, `tail/rank-0.json`, checkpoint metadata and saved evaluation are the receipts for the above. The historical W38 rank receipts show BF16, deterministic PyTorch with errors enabled, cuBLAS workspace `:4096:8`, math SDPA, and FA3 disabled on NVIDIA L40S with PyTorch 2.9.1+cu128 and CUDA 12.8.

## Validation selection and reproducibility

48.60% is the best of many validation-evaluated checkpoints. W38's fixed-endpoint `stack512-short` means over SFT seeds 1, 2 and 42 were:

| Frozen base | Tail 50 | Tail 75 | Tail 100 | Tail-100 sample SD |
|---|---:|---:|---:|---:|
| Seed 123 | 45.30% | 44.96% | 45.40% | 2.83 pp |
| W2 seed 42 | 39.44% | 38.66% | 42.52% | 2.45 pp |

The three seed-123 tail-100 runs scored 44.38%, 43.22%, and 48.60%. The six-seed W2 `stack512-short` control in [W44 and W48](sft-combo-w48/RESULTS.md) averaged 43.00%, 40.47%, 39.11%, and 41.62% at tails 25, 50, 75, and 100, respectively. The six-seed tail-100 SD was 1.92 pp. W42 tested the related `stack512` recipe on W2 with the longer 2,220-update LR horizon. Its six-seed means at those same steps were 42.80%, 41.51%, 41.69%, and 42.18%. Its collected report is `/scratch/bche/cs433-stack512-confirm-w42-bfcd01/results.md`. A six-seed panel for the submitted seed-123 base remains unmeasured.

The base used the ordinary four-rank training backend. Its seed audit proves initialization and initial RNG provenance. Byte-identical reproduction of the complete weights is not expected. W38 used strict deterministic SFT on fixed inputs and hardware, and [W27](deterministic-training/RESULTS.md) demonstrated byte-identical strict parent reruns for a related recipe. The fixed-base W38 seed results suggest several percentage points of variation across seeds. The [W22 cold rebuild audit](variance-audit/RESULTS.md) measured shifts of 6.88 to 9.33 pp in three-seed means for earlier d14 runs that rebuilt the base and SFT. This gives a scale for additional variation, with no measured prediction interval for a fresh rerun of this exact lineage or for the hidden suite.

## Full rebuild

Run from the repository root inside a four-L40S allocation. Use a fresh data directory and an empty submission destination. The historical base job took 1h 59m 56s including BPB measurements and the W38 parent, tail and three validation evaluations took 42m 11s. Cold catalog preparation, tokenizer training and environment setup add to those times.

```bash
NPROC=4 NANOCHAT_BASE_DIR="$(mktemp -d)" SUBMISSION_DIR=submission-w38 bash runs/experiment.sh
source .venv/bin/activate
python -m scripts.evaluate --submission submission-w38
```

`EXPERIMENT_SMOKE=1` exercises the same stages with one GPU, a depth-4 base, short update counts and 16 validation problems. The full tokenizer and data recipe are retained.

The [packaged dry-run](submission-best/evaluate.log) reproduced 48.5981% and reported `OK, within budget`. See the [submission receipt](submission-best/README.md) for weight hashes, the data and FLOP checks, and the smoke job.
