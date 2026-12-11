# Brief: split2 soup + code RL (53.10%)

**Official validation score: 53.10%** (`scripts.evaluate --submission`, status OK, within budget). This is our current best checkpoint. Strict ledger: 2,998,445,168,526,137,856 FLOPs, which is 99.95% of 3e18 with measured RL FLOPs and no tolerance used. Evidence lives in the [package README](../submission-rl-code/README.md) and full study results in [RESULTS.md](RESULTS.md).

| Subset | Score |
|---|---:|
| Arithmetic | 84.00% |
| GSM8K Easy | 44.22% |
| Python Math | 71.00% |
| MBPP Easy | 13.19% |
| **Final (½ math + ½ code)** | **53.10%** |

## How it was made

1. **Pretraining (W2 base, shared).** d14 model, 4,737 updates. Mixture fineweb 0.2 / finemath 0.4 / codeparrot 0.4 from plain catalog shards. Cost 2.830e18 FLOPs (94.3%).
2. **Two SFT lineages from the same base.** Each lineage gets its own seed (53201 and 53202):
   - **Parent**: 457 updates at 512 positions, batch 192, LR horizon 716. Keeps only whole conversations of at most 512 positions, with boundary-isolated attention masks (the stack512 recipe).
   - **Tail**: 25 updates at 192 positions, batch 512, mix `gsm8k:16,mbpp:8,tinygsm:0.125`. Init LR frac 0.4, horizon 150, fresh optimizer.
   - The parents are shorter than in the no-RL recipe (457 instead of 733 updates). That frees about 2% of the budget for RL.
3. **Soup.** Uniform float64 average of the two lineages' weights (50/50), giving one checkpoint. Costs no training FLOPs.
4. **Code-only RL on the soup.** Stock `scripts.chat_rl`, with only the token count and starting checkpoint set: 40,014,516 code tokens over 841 steps. Measured cost 6.03e16 FLOPs (2.0%). The math token count is 0.
5. **Packaging.** `make_submission`, official `evaluate --submission`, `check_flops` passed. All saved RL checkpoints stayed below 3e18 mid-run.

| Stage | FLOPs | Share of B |
|---|---:|---:|
| Pretraining | 2.830e18 | 94.34% |
| SFT (2 parents + 2 tails) | 1.080e17 | 3.60% |
| RL (code) | 6.034e16 | 2.01% |
| **Total** | **2.998e18** | **99.95%** |

## How much RL adds

| Arm (same shortened parents) | Soups | Mean |
|---|---|---:|
| No-RL control | 48.34 / 39.20 | 43.77% |
| **Soup then code RL** | 52.82 / **53.10** | **52.96%** |
| Soup then math+code RL | 48.11 / 41.90 | 45.01% |

- Against the matched control, code RL adds about +9 pp. Against the six-soup no-RL recipes (split2-t25 47.53%, split2-t50 46.19%) it adds +5 to +7 pp.
- Most of the gain is on code: MBPP rose from about 4% to 13%, and Python Math reached 71%. This fits the W60 finding that SFT alone memorizes MBPP train items without generalizing.
- The W55 dose curve agrees. Code RL peaked near 40M tokens, and very large doses (188M) hurt.

## Caveats

- **Only two soups so far.** The selected package is the better of the two. Four more replicates with matched controls are running in W53 to get a six-soup mean.
- **Reproducibility is not yet verified.** W64 is rerunning SFT, soup and RL twice from the frozen W2 base on different nodes (`runs/repro-rl-code/`). `runs/experiment.sh` will switch to this recipe only if those reruns match. The standalone runner is `runs/experiment-rl-code.sh`.
- **Grading uses a hidden test suite.** A validation-selected peak usually drops there, so the recipe mean is the better forecast.
- **Planned vs measured RL budget.** The first math RL arms overshot 3e18 by up to 1.5e14 FLOPs and were discarded. The reruns use a 2.5% safety margin on the RL tokens.
