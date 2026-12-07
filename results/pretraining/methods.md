# Training recipes and experiment controls

Start with [runs.csv](runs.csv) for the validation scores and [checkpoints.csv](checkpoints.csv) for the frozen base weights on Kuma. Each evaluation row identifies its base and downstream recipe. Join the two tables on `base_id`. A base can have separate base-only, fixed-SFT and Marin-SFT evaluations. The two historical Marin runs link directly to his original files in the repository root. Their original base metadata was unavailable for independent verification.

## Experiment design and hyperparameters

Mixtures below are FineWeb / FineMath / CodeParrot token proportions. The reference pretraining configuration is d12, width 768, context 1,024, global batch 512, Muon matrix LR 0.02, cooldown fraction 0.65 and initialization seed 42. The base metadata indexed for each run contains the full recorded argument set, including embedding and unembedding learning rates, weight decay and warmup. SFT settings have their own columns in the score table. A blank learning-rate argument means that no explicit override was recorded; the effective matched optimizer settings for Marin runs are documented in the ranking report.

| Study | Variable and tested values | Comparator and fixed conditions | Evidence |
|---|---|---|---|
| Original baseline | Course runner with dataset-driven SFT stopping | FineWeb, 2,520 pretraining steps and 84 observed SFT steps | [Evaluation](bases/baseline/pre2520_sft84/pre2520_sft84_original-baseline.json) |
| Allocation, coarse | 42, 84, 168, 336 fixed SFT steps | 2,604 total updates; the 84-step fixed control is a separate run from the original baseline | [Data](bases/coarse/) |
| Allocation, refinement | 126, 147, 189, 210 SFT steps | Same 2,604 updates; compare to the coarse 168-step run | [Data](bases/refinement/) |
| Allocation, full budget | 417, 477, 537 SFT steps | 7,394 total updates; rounded counterparts of the 147-, 168- and 189-step smaller-budget runs | [Data](bases/full-budget/) |
| Domain mixture | 50/30/20 and 20/40/40 | 100/0/0; 2,457 pretraining steps and 147 fixed SFT steps | [Report](../../runs/pretraining-mixture/RESULTS.md) |
| Domain substitution | Replace 40% of FineWeb with FineMath, CodeParrot, or both | 100/0/0, 60/40/0, 60/0/40 and 20/40/40; common held-out FineWeb BPB | [Factorial contrasts](../../runs/pretraining-factorial/RESULTS.md) |
| Pretraining matrix LR | 0.01, 0.02, 0.04 | 60/40/0; same effective fixed-SFT optimizer settings | [Report](../../runs/pretraining-matrix-lr/RESULTS.md) |
| Pretraining cooldown | 0.25 vs 0.65 of training spent in decay | Paired within both FineWeb and 20/40/40; one continuous schedule | [Report](../../runs/pretraining-cooldown/RESULTS.md) |
| Initialization seed | 42 and 123 | Matched 100/0/0 vs 60/40/0 at each seed | [Report](../../runs/pretraining-seedcheck/RESULTS.md) |
| Near-duplicate filtering | CPU audit of 8,192 sampled FineMath documents | Estimated affected token share 1.16%; below the preregistered 2% GPU-training gate | [Audit](../../runs/pretraining-filter/RESULTS.md) |
| Curriculum order | Front-loaded vs late-loaded FineMath | Same target exposures, source streams and 2,457 updates; submitted as Kuma array 5226743. Pending at this publication snapshot | [Protocol](../../runs/pretraining-curriculum/README.md) |
| Marin SFT transfer | Five frozen bases under the same sl192 downstream setup | 192-token context, fresh optimizer, 871 actual updates; the 0.01 pretraining arm explicitly pins its SFT matrix LR to 0.02 | [Ranking and diagnostics](../../runs/pretraining-cooldown/marin-integration/ranking/RANKING.md) |
| Prediction failure audit | Reanalysis of nine archived validation prediction sets | Same released problem IDs and scorer; reuses existing evaluations | [Report](../../runs/sft-failure-audit/REPORT.md) |

## Reading the results

All indexed scores are for the 638-item public validation suite. Columns ending in `_pct` use percentages. The official score weights the four subsets equally. The best observed original-allocation result was 9.66%; the full-budget allocation sweep peaked at 6.67%. With fixed 147-step SFT, the short-cooldown 20/40/40 run scored 11.7051%. Under Marin SFT this base scored 25.6371%; the pre2394 replay scored 25.7518%. Compare pretraining effects within a fixed SFT recipe and compute budget. Individual study reports give paired uncertainty and seed coverage.

The [allocation figure](figures/validation-scores-by-allocation.png) and its source table cover the allocation studies. The original allocation baseline has aggregate metrics only. Controls reused in multiple analyses have a single evaluation row and can be located via the study report. The CPU audit and pending curriculum runs appear in the design table only.

## Using the evidence

From the repository root, run `python results/pretraining/build_index.py` to verify prediction counts, subset accuracies and available checkpoint ledgers, and regenerate both index tables. Paths in the CSV files are relative to the repository root, except for the absolute Kuma directories. Weight hashes identify the checkpoint contents; the underlying scratch files are subject to SCITAS retention.

For example, compare the team reference, our replay and the cooldown base with Marin's plotting script:

```bash
NANOCHAT_BASE_DIR=. python plot_results.py sl192.json \
  results/pretraining/bases/refinement/pre2394_sft210/pre2394_sft210_sl192.json \
  results/pretraining/bases/cooldown/20-40-40/20-40-40_sl192.json
python analyze.py results/pretraining/bases/cooldown/20-40-40/20-40-40_sl192_outputs.jsonl
```

The original training runs used course commit `a5c7c4a` with the opt-in fixed-step SFT change and the study-specific runners under `runs/`. Marin integration used team commit `9796ab994331a7eabc27792091aedb5c76e2dd2d`. The training scripts document their cluster paths and required data caches.

## Adding a base or evaluation

1. Find the frozen model in `checkpoints.csv` by ledger UID. Its `base_id` is the relative directory under `bases/`. For example, all evaluations of the short-cooldown 20/40/40 weights are in [one folder](bases/cooldown/20-40-40/).
2. For a new evaluation, use an English recipe name such as `sl192_v2`. In that folder, save `<arm>_<recipe>.json` (official summary), `<arm>_<recipe>_outputs.jsonl` (per-item records), and `<arm>_<recipe>-meta.json` (SFT checkpoint metadata). For a base-only evaluation use the recipe name `base` and the existing `base-meta.json`. Historical runs without saved predictions have a blank predictions path.
3. For a new frozen base, create `bases/<study>/<arm>/base-meta.json` from the original checkpoint. Add the SHA-256 and absolute Kuma weight path to `base-weights.sha256`. New studies follow the shared cluster convention `/scratch/bche/results/checkpoints/pretraining/<study>/<arm>/model_<step>.pt`. Earlier allocation weights retain their original Kuma paths.
4. From the repository root run `python results/pretraining/build_index.py` and commit the regenerated indexes with the evidence. The index reads training hyperparameters from checkpoint metadata and checks the SFT lineage against the enclosing base. Run identifiers use `<study>/<arm>/<recipe>`; use `sft_recipe` to select a downstream protocol across studies. The original Marin files remain addressable at the repository root.

[Shared corpus manifests](data/manifests/) and [fingerprints](data/fingerprints.json) identify the reused mixture-study inputs. The study-specific controls, analysis code and Slurm receipts live under `runs/`. To regenerate the allocation figure from the score index, run `python results/pretraining/figures/plot_validation_scores.py`.
