# W12 FineWeb selection ablation

| Arm | Selection score |
|---|---|
| `markers` | W10's capped sum of math, code and formula markers |
| `quality` | W10's English confidence and length terms minus the digit/symbol penalty |
| `random` | Uniform sampling without replacement using PCG64 seed 43312 |

The ranking pool uses the ten FineWeb catalog shards in `catalog-lock.json`, the original W10 protected holdout digest file and the first eligible raw row for each text SHA-256. Score ties use ascending digest. All three memberships keep one quarter of the unique eligible pool. The preparation job verifies the original W10 full-rule membership hash before running the course data pipeline. The W2 FineMath and CodeParrot manifests, fixed tokenizer, W10 training code and Combo B wrappers are shared inputs.

## Cluster workflow

Use the runner in `/scratch/bche/cs433-pretrain-selection-ablation-aa54e4a/runner` on Jed and Kuma. The runner's `upstream` directory contains the following W10 files from `runs/pretrain-selection/`.

| Source | Runner path |
|---|---|
| `select.py` | `upstream/w10_selector.py` |
| `selection_filters.py` | `upstream/selection_filters.py` |
| `evidence/selection/selection.json` | `upstream/w10-selection.json` |

1. Run `prepare.sh` through the Jed academic partition with 12 CPUs and 48 GiB of memory. The job uses the existing W10 raw shard cache and reads the protected digest list from the W10 transfer directory. It stages the checksummed course-built corpus in `$HOME/.cs433-transfer/` for Kuma.
2. Record the Jed job ID and `sacct` receipt as `prep-job-id` and `jed.psv` in the Kuma run root. Run `submit.sh` on Kuma to validate the corpora and budget, then queue three four-L40S pretraining tasks and nine one-L40S Combo B tasks. The SFT array waits for all pretraining tasks. Each base task saves the model and optimizer shards every 1,000 steps and at step 6,977, then measures BPB on all three frozen W10 proxy splits.
3. Run `collect.sh` on Kuma after the arrays finish. The report validates the checkpoint lineage and official evaluator receipts, checks the packed BPB token digests against W10, and uses paired item and SFT-seed intervals for both tail checkpoints.

The W12 random arm controls for the candidate-pool difference in W10 versus W2. The three W12 arms and W10's full rule give matched comparisons across the four selection policies. Each arm has one pretraining seed and three Combo B SFT seeds.
