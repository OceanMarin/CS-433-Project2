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
| Curriculum order | Front-loaded vs late-loaded FineMath | Same target exposures, source streams and 2,457 updates; submitted as Kuma array 5226743. Both tasks completed; front-loaded minus late-loaded was +1.35 points after fixed SFT | [Protocol](../../runs/pretraining-curriculum/README.md) |
| Marin SFT transfer | Five frozen bases under the same sl192 downstream setup | 192-token context, fresh optimizer, 871 actual updates; the 0.01 pretraining arm explicitly pins its SFT matrix LR to 0.02 | [Ranking and diagnostics](../../runs/pretraining-cooldown/marin-integration/ranking/RANKING.md) |
| Prediction failure audit | Reanalysis of nine archived validation prediction sets | Same released problem IDs and scorer; reuses existing evaluations | [Report](../../runs/sft-failure-audit/REPORT.md) |
| Full-budget Marin SFT | FineWeb d12 bases at 6,857 and 6,977 updates, plus seeds 1, 2 and 42 and the seed-42 checkpoint trajectory | sl192, fresh optimizer, 871 final updates | [Replay](../../runs/fullbudget-sl192/RESULTS.md) · [Seed study](../../runs/fullbudget-sl192-seeds/RESULTS.md) |
| Full-budget mixture and warmdown | d12 and d14 20/40/40, with d12 FineWeb at warmdown fractions 0.25 and 0.65 | Three sl192 SFT seeds per base in the matched comparison | [Mixture](../../runs/fullbudget-pretrain/RESULTS.md) · [Warmdown](../../runs/fullbudget-pretrain-wd/RESULTS.md) |
| Combo B base selection and depth | d10, d12, d14 and d16 20/40/40 | Approximately 2.83e18 pretraining FLOPs, one pretraining seed per depth, three SFT seeds, and a parent length within the compute cap | [Size](../../runs/pretrain-size/RESULTS.md) · [Base selection](../../runs/base-selection/RESULTS.md) |
| Full-budget d14 robustness | 20/40/40 at initializations 42 and 123, plus 60/40/0 at 42 | Same 4,737 pretraining updates and low-LR SFT tail at updates 50, 75 and 100 for each of three SFT seeds | [Report](../../runs/pretrain-d14-check/RESULTS.md) |
| Full-budget d12 mixture | 100/0/0, 60/40/0, 40/40/20 and 20/40/40 | 6,977 pretraining updates, Combo B at tail updates 75 and 100 for three SFT seeds | [Report](../../runs/pretrain-mixture-full/RESULTS.md) |
| Warmdown data annealing | Switch 20/40/40 to 0/60/40 during warmdown | W2 d12 constant mixture, plus a lower tail LR check on the annealed base | [Report](../../runs/pretrain-schedule/RESULTS.md) |
| FineWeb selection | Rule-based and classifier selection from the same candidate pool | d12 20/40/40, common downstream recipe and three SFT seeds | [Report](../../runs/pretrain-selection/RESULTS.md) |
| Final d14 SFT | Reduce parent LR, add broad Magicoder, or reduce tail LR | W2 d14 20/40/40, matched Combo B controls, three SFT seeds and tail checkpoints at 50, 75 and 100 | [Report](../../runs/sft-final-d14/RESULTS.md) |
| Full-budget FineWeb SFT | Calculator, code, Combo A/B and SFT schedule comparisons | Reuse the 6,977-step FineWeb d12 base, with shared control evaluations indexed once | [Calculator](../../runs/sft-calculator/RESULTS.md) · [Code](../../runs/sft-code/RESULTS.md) · [Combo](../../runs/sft-combo/RESULTS.md) · [SFT schedule](../../runs/sft-schedule/RESULTS.md) |

## Reading the results

All indexed scores are for the 638-item public validation suite. Columns ending in `_pct` use percentages. The official score weights the four subsets equally. The best observed original-allocation result was 9.66%; the full-budget allocation sweep peaked at 6.67%. With fixed 147-step SFT, the short-cooldown 20/40/40 run scored 11.7051%. Under Marin SFT this base scored 25.6371%; the pre2394 replay scored 25.7518%. Compare pretraining effects within a fixed SFT recipe and compute budget. Individual study reports give paired uncertainty and seed coverage.

The [allocation figure](figures/validation-scores-by-allocation.png) and its source table cover the allocation studies. The original allocation baseline has aggregate metrics only. Controls reused in multiple analyses have a single evaluation row and can be located via the study report. The CPU-only filtering audit is listed in the design table. The two curriculum bases and four evaluations are indexed.

## Using the evidence

From the repository root, run `python results/pretraining/build_index.py` to verify prediction counts, subset accuracies and available checkpoint ledgers, and regenerate both index tables. Paths in the CSV files are relative to the repository root, except for the absolute Kuma directories. Weight hashes identify the checkpoint contents; the underlying scratch files are subject to SCITAS retention.

For two-stage SFT, the index records the tail update and tail settings. SFT FLOPs include both parent and tail. The checkpoint metadata preserves both stages. [SFT weight paths](sft-weights.csv) records the original Kuma checkpoint for each newly indexed SFT evaluation.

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
2. For a new evaluation, include the SFT seed and checkpoint step in the recipe name, for example `comboB-s1-t100`. In that folder, save `<arm>_<recipe>.json` (official summary), `<arm>_<recipe>_outputs.jsonl` (per-item records), and `<arm>_<recipe>-meta.json` (SFT checkpoint metadata). Hard-link the weights into `checkpoints/sft/<run_id>/` (see step 3) and add the run ID and both paths to `sft-weights.csv`. For a base-only evaluation use the recipe name `base` and the existing `base-meta.json`. Historical runs without saved predictions have a blank predictions path.
3. For a new frozen base, create `bases/<study>/<arm>/base-meta.json` from the original checkpoint. Add the SHA-256 and absolute Kuma weight path to `base-weights.sha256`. New studies use `/scratch/bche/results/checkpoints/pretraining/<study>/<arm>/base/model_<step>.pt`. Existing weights retain their original Kuma paths. SFT weights are hard-linked, without copying, to `/scratch/bche/results/checkpoints/sft/<run_id>/model_<step>.pt` with their `meta_<step>.json`. Record that path in the `kuma_sft_weights` column of `sft-weights.csv` and the original run-directory path in `run_directory_weights`. The `results/checkpoints` tree grants read access to the teammate accounts. Use `ln`, not `cp`: the run directories and `results/` are on the same GPFS file system, so a hard link keeps the weights after the run directory is deleted.
4. From the repository root run `python results/pretraining/build_index.py` and commit the regenerated indexes with the evidence. The index reads training hyperparameters from checkpoint metadata and checks the SFT lineage against the enclosing base. Run identifiers use `<study>/<arm>/<recipe>`; use `sft_recipe` to select a downstream protocol across studies. The original Marin files remain addressable at the repository root.

[Shared corpus manifests](data/manifests/) and [fingerprints](data/fingerprints.json) identify the reused mixture-study inputs. The study-specific controls, analysis code and Slurm receipts live under `runs/`. To regenerate the allocation figure from the score index, run `python results/pretraining/figures/plot_validation_scores.py`.
