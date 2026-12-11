# Project brief: pretraining + SFT under 3e18 FLOPs

Status as of 2026-12-11. No RL. All data are catalog rows built with `scripts.prepare_data`. The tokenizer, evaluator, engine and optimizer are unchanged.

## Best results on the 638-item validation suite

| Candidate | Score | FLOPs | Notes |
|---|---:|---:|---|
| **split2 soup + code RL** (W53) | **53.10%** packaged (r02; r01 52.82%); matched no-RL control mean 43.77% over 2 soups; six-soup panel and reproducibility check (W64) running | 2.99845e18 (measured) | Two 457-update stack512 parents with 25-update tails, averaged, then 40M code-only tokens of stock `scripts.chat_rl`. Official evaluate --submission: OK, within budget; MBPP 13.2% (was 4.4%). [Brief](runs/rl-soup/BRIEF.md) · [Package](runs/submission-rl-code/README.md) |
| split2-t50 soup (W52) | **52.49%** submitted package (W59 rerun, byte-identical on two nodes); recipe mean **46.19%** over 6 soups (SD 3.24); archived W52 r01 was 50.56% | 2.99994e18 | Two lineages, each a 708-update parent plus a 50-update tail, averaged. Package verified at 52.49% (OK, within budget); `runs/experiment.sh` now runs this recipe. [Package](runs/submission-split2-t50/README.md) |
| split2 soup (W41b) | **47.76%** mean of 3 soups (48.88 / 47.28 / 47.11) | 2.99994e18 | Two independent SFT lineages, weights averaged. SD 0.97 pp across seeds, so reruns are stable. Package for split2-r01 is verified at 48.88% (OK, within budget). [Brief](runs/weight-averaging/w41b/BRIEF.md) · [Package](runs/submission-split2/README.md) |
| Best single checkpoint (W38 stack512-short, seed-123 base, seed 42, tail 100) | 48.60% | 2.99994e18 | Picked as the best of many validation-evaluated seeds, so a rerun is expected near the recipe mean of about 45%. The package is verified (OK, within budget). [Package](runs/submission-best/README.md) |
| Single-lineage recipe mean (W42 stack512, 6 seeds) | 42.80% | 2.99154e18 | The reference that split2 is compared against |
| Course baseline (d12, FineWeb only) | 7.9% | 1.06e18 | |

split2 beats the single-lineage control by **+4.96 pp** (paired item 95% CI [+2.93, +6.99]).

## What we changed

1. **Model.** We use d14 (14 layers, width 896) instead of d12. The nanochat architecture is otherwise unchanged; soft-qk, swiglu and similar variants did not help.
2. **Pretraining.** We use the full budget: 4,737 updates of 512 × 1,024 tokens, 2.83e18 FLOPs, 94% of B.
   - Mixture: 20% FineWeb, 40% FineMath and 40% CodeParrot. These are plain catalog shards: 4, 10 and 8 shards respectively, with no filtering.
   - Warmdown: 25%. Muon matrix LR: 0.02.
3. **SFT in two stages.**
   - **Parent.** Whole conversations packed at 512 positions, mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`.
   - **Tail.** A short fresh-optimizer tail at 192 positions, mixture `gsm8k:16,mbpp:8,tinygsm:0.125`. The tail installs calculator tool use: Arithmetic rises from about 10% to about 60%.
4. **Weight averaging (split2).** We train two lineages, each a 733-update parent plus a 25-update tail, from the same base and average them uniformly.
5. **Checkpoint selection.** Checkpoints are chosen on the validation suite at tails 25, 50, 75 and 100, as the rules allow.

## Score progression (multi-seed means)

| Stage | Score |
|---|---:|
| Course baseline | 7.9% |
| d14 base with full budget and the 20/40/40 mixture | ≈39.5% |
| Stacked two-stage SFT | 41.8% |
| stack512 | 42.8% |
| split2 soup (25-update tails) | 47.8% |
| split2 soup with 50-update tails (submitted) | **52.5%** package; 46.2% six-soup mean |

## Negative results (each measured against a paired control)

- **Pretraining:** other mixtures, document packing, pretraining weight averaging, added arithmetic data, optimizer variants, and moving compute from pretraining to SFT (cut10, cut20).
- **SFT:** the gsm24 parent and calculator-focused parent/tail redesigns (W46).
- **Combinations:** stack512-short + gsm24 + Magicoder (W48).
- **Not confirmed:** Magicoder improved results on the W2 base but failed the pre-registered criterion on the seed-123 base.

## In progress

- **W51:** split2 on the seed-123 base with stack512-short and Magicoder parents. This is the main path past 50%.
- **W49b:** package split2 as the submission and write `runs/experiment-split2.sh`.
- **W50:** more seeds on the seed-123 base.
- **W47:** rerun of the architecture SFT.

## Where things are

- Results catalog: `results/pretraining/`. Run `python results/pretraining/build_index.py` to verify it (1,114 evaluations, 69 bases).
- Study write-ups: `runs/<study>/RESULTS.md`.
- Experiment runner: `runs/experiment.sh`. It currently rebuilds the 48.60% checkpoint; we will switch it to split2 once that package is verified.
