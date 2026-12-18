# Allocating 3e18 FLOPs across pretraining, model soups and code RL

CS-433 Project 2 (Option A). We train a math-and-Python language model from scratch under a fixed budget of 3e18 training FLOPs, using an adapted fork of [nanochat](https://github.com/karpathy/nanochat).

## Result

| | |
|---|---|
| Submitted checkpoint, validation score | **53.10%** |
| Recipe mean over 7 replicates | 51.43% (SD 1.69) |
| Training compute | 2.998e18 FLOPs (99.95% of B) |
| Declared C_data | 0 |
| Weights (submitted package) | [huggingface.co/makisekurisu123/cs433-p2-d14-rl-code](https://huggingface.co/makisekurisu123/cs433-p2-d14-rl-code) |

| Stage | Setting | FLOPs | Share of B |
|---|---|---:|---:|
| Pretraining | d14 (399M params), 4,737 updates of 512 x 1,024 tokens, FineWeb/FineMath/CodeParrot 20/40/40 | 2.830e18 | 94.34% |
| SFT, two branches | seeds 53201 and 53202; each a 457-update 512-position parent (GSM8K:MBPP:TinyGSM:MetaMathQA = 8:16:2:1) and a 25-update 192-position tail (16:8:0.125) | 1.080e17 | 3.60% |
| Weight averaging | uniform average of the two branches | 0 | 0% |
| RL | stock `scripts.chat_rl`, code domain only: 40,014,516 tokens, 841 updates, 0 math tokens | 6.034e16 | 2.01% |

## Reproduce

```bash
NPROC=4 bash runs/experiment.sh
```

Run from the repository root on CUDA GPUs (we used L40S). Pretraining uses `NPROC` ranks; SFT and RL use one GPU. The script installs the environment with `uv`, prepares the catalog data, trains the fixed tokenizer, pretrains, trains and averages the two SFT branches, runs RL, checks the ledger against 3e18 and then packages and evaluates the model with `scripts.make_submission` and `scripts.evaluate --submission`.

The stock RL stage is not bit-deterministic. A rebuild reproduces the ledger and data fingerprints, but not the exact weights: two replays scored 50.80% and 50.43% ([details](runs/repro-rl-code/RESULTS.md)).

## Repository layout

| Path | Contents |
|---|---|
| `runs/experiment.sh` | the experiment runner for the submitted model |
| `runs/submission-rl-code/` | receipts of the submitted package: data card, ledger, `check_flops` and `evaluate --submission` logs |
| `runs/sft-redesign/`, `runs/sft-calculator/`, `runs/repro-rl-code/compat/`, `runs/weight-averaging/` | SFT wrappers (seeding, stop update, boundary-isolated packing) and the averaging script used by the runner |
| `runs/<study>/RESULTS.md` | one folder per experiment, with its scripts and results |
| `results/pretraining/` | index of pretraining runs and evaluations |
| `configs/` | data and mixture configs |
| `nanochat/`, `scripts/`, `tasks/`, `solvers/`, `data/val/`, `my_filters.py` | course starter code |
| `docs/` | the course's original README and project handout |

The course's fixed files (evaluator, solver, engine, data pipeline, tokenizer, optimizer, `scripts/chat_rl.py`, `nanochat/rl.py`, `nanochat/rl_exclude.json`) are unchanged from the starter code.

## Experiments

The design choices in the report come from about 1,000 GPU-hours of experiments. Each `runs/<study>/` folder holds one study's scripts and `RESULTS.md`; raw per-problem outputs are not included.

## License

MIT, as for nanochat. See [LICENSE](LICENSE).
