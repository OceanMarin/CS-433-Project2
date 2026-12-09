# Rebuild the selected d14 checkpoint

The [final SFT search](sft-final-d14/RESULTS.md) selected tail update 75 with an initial LR fraction of 0.4. It scored 39.55% over three seeds. Seed 1 scored 40.30% on the full official validation suite and is the runner default. The three-seed [base comparison](base-selection/RESULTS.md) selected the mixed d14 base.

## Recipe

| Stage | Updates | LR horizon | Geometry | Training FLOPs in the selected lineage |
|---|---:|---:|---|---:|
| d14 base | 4,737 | 4,737 | 512 × 1,024 positions/update, 4 L40S ranks | 2.830116177932452e18 |
| Double sl192 parent | 1,416 | 2,220 | 512 × 192 positions/update, 1 L40S rank | 1.58622724348969e17 |
| Low-LR tail | 75 selected, 100 run | 150 | 512 × 192 positions/update, 1 L40S rank | 8.401627348992e15 |
| Total at tail update 75 | | | | **2.997140529630413e18** |

The base uses [the full-budget data config](../configs/data/fullbudget-pretrain.json) and [20/40/40 pretraining mixture](../configs/mixtures/fullbudget-pretrain.json), full attention window `L`, and 0.25 warmdown. Four FineWeb shards also train the fixed tokenizer. FineMath uses ten shards and CodeParrot uses eight. The SFT data config keeps the 300,000-row TinyGSM cap and includes uncapped MetaMathQA.

Both SFT stages start fresh optimizers and use a per-device batch of 32. The parent uses `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, inherits the base learning rates, and applies an initial LR fraction of 0.8. The tail uses `gsm8k:16,mbpp:8,tinygsm:0.125`, sets embedding, unembedding and matrix rates to 0.3, 0.008 and 0.02, and applies an initial LR fraction of 0.4. The Kuma tail checkpoint metadata records a 150-update LR horizon and a 100-update stop, with a checkpoint every 25 updates. The same horizon is used in the rebuild. The ledger through tail update 100 is 2.999941072080077e18 FLOPs. There is zero RL and zero model-based data selection.

The SFT trainer exposes the historical launch behavior in repository code. `--seed` reseeds PyTorch and shuffles the assembled training mixture with the matching Python RNG, preserving the canonical order at seed 42. Validation-mixture order is inherited from the course code. `--stop-after` caps completed updates and retains the original prefetch-based LR progress and one-pass loader stop. The existing `--fixed-steps` option continues to support fixed-horizon sweeps. The historical wrapper's per-source target counts are diagnostic only.

## Full rebuild command

Run from the repository root inside a four-L40S allocation. `NPROC` controls base pretraining, and SFT and evaluation use one GPU. `SFT_SEED` sets the seed in both SFT stages and defaults to 1. The base keeps the course seed of 42.

```bash
NPROC=4 SFT_SEED=1 NANOCHAT_BASE_DIR="$(mktemp -d /scratch/bche/cs433-d14-rebuild.XXXXXX)" bash runs/experiment.sh
```

Allow approximately **2 h 40 min to 3 h** for training, evaluation and packaging, plus **roughly 45 to 90 min** for a cold corpus, tokenizer and environment, subject to download and filesystem throughput. This is a planning estimate based on the W2 d14 pretraining receipt and the parent and tail timings from the base comparison and final SFT search. Queue wait is additional.

The runner sends `sft:t-s1:75` to both the official evaluator and the packager for seed 1. The evaluation JSON and predictions are written to `results/`. The submission receives the selected checkpoint, tokenizer, manifests, and [data card notes](../configs/data/experiment-card.json) through `make_submission --data-card`. Use `python -m scripts.evaluate --submission submission/` to verify the packaged checkpoint.

## Verification

- Local Bash syntax, Python compilation, data card JSON parsing, SFT CLI help, and invalid cap checks passed.
- The d14 CPU FLOP check passed at the checker's default 256-token length. The separate 1,024-token check matched training and decode FLOPs, while prefill was 6.76% below the dense CPU math-SDPA measurement. The formula counts causal attended pairs. The CPU math path computes dense pairs before masking, accounting for the difference. The training ledger uses the matching training estimate.
- Kuma smoke job `5232374` completed in **3m 40s** on four L40S GPUs. With `EXPERIMENT_SMOKE=1`, it checked the prepared SFT sources, trained the fixed tokenizer, ran two base updates and two parent updates, and packaged update 2 of a three-update tail. The model file matched the selected tail checkpoint byte for byte. All seven data fingerprints and both rebuilt tokenizer files matched the historical inputs. The three-stage ledger totaled **65,345,990,492,160 FLOPs**, with no manifest warnings and all seven `how_used` entries present.
- Packaged evaluation ran all 638 official validation problems and reported **1.66%** for the short-run model. Arithmetic was **0.50%**, GSM8K Easy **6.12%**, Python Math **0.00%**, and MBPP Easy **0.00%**. The evaluator reported `OK, within budget`. The log and artifacts are under `/scratch/bche/cs433-rebuild-smoke-ctx_4d1bd24e74e2/`, with the full evaluation in `repo/results/packaged-smoke.json`.
- Setup attempt `5232345` hit an older suite signature on two symlinked SFT manifests. Attempt `5232348` rebuilt TinyGSM and MetaMathQA from cached raw inputs with matching fingerprints, then exposed an uninitialized BPB field when saving before the first validation. The trainer now records an empty BPB field until it measures validation loss. The successful retry used the rebuilt SFT data and the same prepared pretraining corpus. The cold full-budget rebuild and its measured score remain pending.
