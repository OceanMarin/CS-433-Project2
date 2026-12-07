# CS-433 pretraining and SFT allocation results

All results use the 638-problem public validation set. Each configuration was run once. The original baseline used its built-in SFT stopping rule. The allocation sweeps used fixed SFT step counts.

| Run | Validation score | SFT share |
| --- | ---: | ---: |
| Original baseline, 2,520 pretraining steps and 84 SFT steps | 7.86% | 3.23% |
| Best observed smaller-budget run, 2,457 pretraining steps and 147 SFT steps | 9.66% | 5.65% |
| Best observed full-budget run, 6,977 pretraining steps and 417 SFT steps | 6.67% | 5.64% |

- `evaluations/` contains evaluation JSON, checkpoint metadata and the recorded per-problem predictions. The original baseline has an evaluation summary and metadata. Per-problem predictions were recorded for the sweeps.
- `checkpoints/` contains 12 final SFT models. Each run also has a `base/` subdirectory with its final pretraining weights, checkpoint metadata, tokenizer and `SHA256SUMS`. The SFT checkpoint checksums are in `checkpoints/SHA256SUMS`.
- `scores.csv` summarizes the results. Scores in this file are fractions on a 0–1 scale.
- `figures/validation-scores-by-allocation.png` plots the two compute budgets. Run `python figures/plot_validation_scores.py` from this directory to recreate the figure with Matplotlib.

The horizontal axis is the SFT share of the run's recorded training FLOPs. The vertical axis is the official aggregate validation score. The best-observed labels identify the highest scores in each panel.

