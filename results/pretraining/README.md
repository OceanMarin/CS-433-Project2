# Pretraining research questions

All task scores below use the same 638 public validation problems. Read across SFT recipes to follow a frozen base. Compare bases within one recipe to study a pretraining change.

## Which pretraining improvements carry over to Marin SFT?

The four bases below received 2,457 pretraining updates under the same compute budget. Each row follows the same weights through two downstream recipes.

| Pretraining recipe | Fixed-147 SFT | Marin sl192 SFT |
|---|---:|---:|
| FineWeb, matrix LR 0.02 | 9.66% | 22.70% |
| 60% FineWeb / 40% FineMath, matrix LR 0.02 | 11.34% | 25.49% |
| 60% FineWeb / 40% FineMath, matrix LR 0.01 | 11.70% | 22.86% |
| 20% FineWeb / 40% FineMath / 40% CodeParrot, cooldown 0.25 | 11.71% | 25.64% |

Replacing 40% of FineWeb with FineMath at matrix LR 0.02 gained 1.68 percentage points under fixed-147 and 2.79 under sl192. The paired 95% item interval for the latter gain was −0.33 to +5.89 points. Halving the pretraining matrix LR on the same 60/40 mixture reversed the ranking across SFT recipes. For the transfer comparison the effective SFT matrix LR was matched across all five sl192 runs.

Marin's archived sl192 scored 26.02%. Our replay on his earlier 2,394-step FineWeb base scored 25.75%. Its lead over the 2,457-step short-cooldown base was 0.115 points (paired 95% interval −3.311 to +3.510). [Original evaluation](../../sl192.json) · [Replay, matched optimizer settings and full ranking](../../runs/pretraining-cooldown/marin-integration/ranking/RANKING.md)

## How should a fixed training budget be split?

The original baseline scored 7.86%. Under the fixed-step recipe, eight allocations at 2,604 total updates peaked at 9.66% with 147 SFT updates (5.65% of training FLOPs). At the full budget, three allocations at 7,394 updates peaked at 6.67% with 417 SFT updates (5.64%). These sweeps used the earlier SFT recipe. [Allocation figure](figures/validation-scores-by-allocation.png) · [All allocation scores](runs.csv)

## Which training data help, and does the effect repeat?

At fixed SFT, replacing 40% of FineWeb with FineMath raised the score for both tested initializations: 9.66% to 11.34% at seed 42 and 8.04% to 11.21% at seed 123. In the four-arm substitution study, adding CodeParrot to the FineMath mixture changed the seed-42 score from 11.34% to 10.92%. The interaction interval included zero. The reports also compare base checkpoints on identical held-out FineWeb text. [Mixture screen](../../runs/pretraining-mixture/RESULTS.md) · [Single-source substitutions and interaction](../../runs/pretraining-factorial/RESULTS.md) · [Second initialization](../../runs/pretraining-seedcheck/RESULTS.md)

## How sensitive are the results to optimization and data order?

- **Peak matrix learning rate.** On the same 60/40 mixture, rates of 0.01, 0.02 and 0.04 scored 11.70%, 11.34% and 9.80% under fixed-147 SFT. Each pairwise item interval included zero. [Learning-rate experiment](../../runs/pretraining-matrix-lr/RESULTS.md)
- **Cooldown duration.** Shortening cooldown from 65% to 25% of pretraining changed the fixed-SFT score by −0.35 points on FineWeb and +0.78 points on 20/40/40. [Cooldown experiment](../../runs/pretraining-cooldown/RESULTS.md)
- **Curriculum order.** The front-loaded and late-loaded FineMath arms target equal packed-token exposure. This branch snapshot contains their protocol and runners; the score index has no completed curriculum evaluations. [Curriculum design](../../runs/pretraining-curriculum/README.md)

## What do the data and error audits explain?

The near-duplicate audit estimated that filtering affected 1.16% of FineMath tokens, below the prespecified 2% threshold for launching the GPU comparison. In the downstream error audit, both archived Marin runs solved zero of 91 MBPP Easy questions, while solving 131 and 114 of 200 Python Math questions. Many saved failure records do not identify a specific cause. [FineMath filtering audit](../../runs/pretraining-filter/RESULTS.md) · [SFT error analysis](../../runs/sft-failure-audit/REPORT.md)

## Experiment design and hyperparameters

[Training recipes and study-by-study controls](methods.md) lists the exact step allocations, hyperparameters, source commits and reproduction commands.

## Checkpoints and results

Use [runs.csv](runs.csv) to find an evaluation by study, base and SFT recipe. Follow its repository-relative paths to the original summary and available predictions. Join its `base_id` to [checkpoints.csv](checkpoints.csv) for the Kuma weight directory, training metadata and SHA-256 digest. Base-only, fixed-147 and sl192 scores are separate evaluations. The archived team references are linked under their original filenames.


## Adding a result

For an existing base, add the evaluator summary, per-item outputs and (for SFT) final checkpoint metadata to its existing folder. Then run `python results/pretraining/build_index.py` and commit the files and regenerated tables. [Naming and new-base instructions](methods.md#adding-a-base-or-evaluation)
