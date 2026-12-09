# sl192 SFT seed variation on the 6,977-update FineWeb base

The three final scores averaged **24.2790%**, with sample SD **2.212 pp** and a **4.150 pp** range. The five seed-42 checkpoints spanned **6.480 pp**. Under a normal approximation, this pilot implies about **8.77 pp** for 80% power with one independent run per condition.

## Final SFT score by seed

| Seed | Slurm task | SFT updates | Official | Arithmetic | GSM8K easy | Python math | MBPP easy | SFT FLOPs | Training total FLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `5229385_0` | 871 | 22.6471% | 26/200 (13.00%) | 31/147 (21.09%) | 113/200 (56.50%) | 0/91 (0.00%) | 6.625934757435802e+16 | 2.896976335106212e+18 |
| 2 | `5229385_1` | 871 | 23.3929% | 11/200 (5.50%) | 42/147 (28.57%) | 119/200 (59.50%) | 0/91 (0.00%) | 6.625934757435802e+16 | 2.896976335106212e+18 |
| 42 | `5229385_2 (W1 training 5229307_0)` | 871 | 26.7969% | 33/200 (16.50%) | 36/147 (24.49%) | 128/200 (64.00%) | 2/91 (2.20%) | 6.625934757435802e+16 | 2.896976335106212e+18 |

The final score ranged from 22.6471% to 26.7969%. The two new seed arms train from the same base weights and inherited pretraining ledger of 2.830716987531854e+18 FLOPs. Each checkpoint is within the 3.0e18 cap.

## Seed-42 checkpoint trajectory

| SFT step | Official | Arithmetic | GSM8K easy | Python math | MBPP easy | Change from previous saved step | Training total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 20.3172% | 34/200 (17.00%) | 32/147 (21.77%) | 85/200 (42.50%) | 0/91 (0.00%) | — | 2.868753352385102e+18 |
| 600 | 22.1369% | 44/200 (22.00%) | 28/147 (19.05%) | 95/200 (47.50%) | 0/91 (0.00%) | +1.820 pp | 2.876360625355751e+18 |
| 700 | 21.5774% | 9/200 (4.50%) | 35/147 (23.81%) | 116/200 (58.00%) | 0/91 (0.00%) | -0.560 pp | 2.883967898326401e+18 |
| 800 | 26.2475% | 19/200 (9.50%) | 41/147 (27.89%) | 133/200 (66.50%) | 1/91 (1.10%) | +4.670 pp | 2.891575171297051e+18 |
| 871 | 26.7969% | 33/200 (16.50%) | 36/147 (24.49%) | 128/200 (64.00%) | 2/91 (2.20%) | +0.549 pp | 2.896976335106212e+18 |

The five sampled checkpoints averaged 23.4152% and ranged from 20.3172% to 26.7969%, with a descriptive SD of 2.918 pp. The final step gained +6.480 pp over step 500 and +0.549 pp over step 800. The points share one training trajectory and include changes in training duration and learning rate. The 871-step rerun differed from the W1 evaluation on 0/638 correctness flags and by +0.000 pp overall.

## Subset spread and single-run sensitivity

| Subset | Seed mean accuracy | Seed SD (pp) | Seed range (pp) | Checkpoint mean accuracy | Checkpoint range (pp) |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 11.67% | 5.62 | 11.00 | 13.90% | 17.50 |
| GSM8K easy | 24.72% | 3.75 | 7.48 | 23.40% | 8.84 |
| Python math | 60.00% | 3.77 | 7.50 | 55.70% | 24.00 |
| MBPP easy | 0.73% | 1.27 | 2.20 | 0.66% | 2.20 |

If two single runs have independent seed effects of equal SD, their difference has estimated SD **3.13 pp**. That gives a plug-in 95% noise scale of **±6.13 pp** and a two-sided 5% alpha, 80% power minimum detectable effect of **8.77 pp**. The calculation uses three seeds on one base and a fixed validation suite. Under the same normal model, the 95% interval for the seed SD is 1.15 to 13.90 pp. The estimate is specific to this base, recipe and validation suite.

The W1 gaps of +4.715 pp against the 6,857 base and +1.045 pp against the strongest ~1e18 reference are both within that pilot noise scale. The lower-budget and 6,857 bases were each evaluated at a single SFT seed in these comparisons, so their seed-averaged differences remain unresolved.

| Frozen-checkpoint comparison | Official change, pp [paired 95% interval] |
|---|---:|
| Seed 1 minus seed 42 | -4.150 [-7.339, -0.930] |
| Seed 2 minus seed 42 | -3.404 [-6.199, -0.638] |
| Seed 1 minus seed 2 | -0.746 [-3.696, +2.164] |

These paired intervals resample problem IDs within the four subsets for fixed checkpoints. They measure item-level uncertainty separately from the training-seed spread.

## Seed implementation and receipts

The fixed recipe uses `gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`, a fresh optimizer, 192-token sequences, 32 sequences per microbatch, 16 microbatches per update, and the 1,120-update cap. Marin’s `compute_init` sets the PyTorch and CUDA RNGs to 42, while `TaskMixture` uses a separate `random.Random(42)` shuffle. The private training entry point reseeds the torch RNGs before loading the base and uses the selected seed for the training mixture permutation. It preserves source membership, fractional slices, held-out order, original model weights and all other recipe settings. The loaded checkpoint replaces the model’s constructor weights. The changed training shuffle feeds the same deterministic best-fit packer. Seed 42 is the W1 run, evaluated again at the five explicit steps with the official evaluator and the same tokenizer. All evaluations cover the same 638 items, with four equally weighted subsets. All 23 protected source hashes matched the course baseline.

Kuma receipts are in `/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9`. Slurm tasks `5229385_0` and `5229385_1` train and evaluate one seed each. Task `5229385_2` evaluates the five stored seed-42 checkpoints serially on one L40S. `job-receipts.psv` and `results.sha256` bind the outputs to the jobs and evidence files.

## `analyze.py` output

### Final seed 1

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   13.0    0.0    0.0   99.5   120     0.0      0.5
gsm8k_easy     147   21.1    0.0    0.0  100.0   167     0.0      0.0
python_math    200   56.5    3.5    0.0    0.0   187     0.0      0.0
mbpp_easy       91    0.0    0.0    0.0    0.0   219     0.0      0.0
```

### Final seed 2

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200    5.5    0.0    0.0   96.5   161     0.0      3.5
gsm8k_easy     147   28.6    0.0    0.0  100.0   162     0.0      0.0
python_math    200   59.5    1.0    0.0    0.0   179     0.0      0.0
mbpp_easy       91    0.0    0.0    0.0    0.0   221     0.0      0.0
```

### Seed 42 at update 500

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   17.0    0.0    0.0   99.5    87     0.0      0.5
gsm8k_easy     147   21.8    0.0    0.0  100.0   164     0.0      0.0
python_math    200   42.5    0.0    0.0    0.0   227     0.0      0.0
mbpp_easy       91    0.0    0.0    0.0    0.0   319     0.0      0.0
```

### Seed 42 at update 600

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   22.0    0.0    0.0   96.0   129     0.0      4.0
gsm8k_easy     147   19.0    0.0    0.0  100.0   177     0.0      0.0
python_math    200   47.5    1.0    0.0    0.0   218     0.0      0.0
mbpp_easy       91    0.0    0.0    0.0    0.0   312     0.0      0.0
```

### Seed 42 at update 700

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200    4.5    0.0    0.0   85.0   158     0.0     15.0
gsm8k_easy     147   23.8    0.0    0.0  100.0   167     0.0      0.0
python_math    200   58.0    0.0    0.0    0.0   185     0.0      0.0
mbpp_easy       91    0.0    0.0    0.0    0.0   221     0.0      0.0
```

### Seed 42 at update 800

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200    9.5    0.0    0.0   99.5   118     0.0      0.5
gsm8k_easy     147   27.9    0.0    0.0  100.0   172     0.0      0.0
python_math    200   66.5    0.0    0.0    0.0   179     0.0      0.0
mbpp_easy       91    1.1    0.0    0.0    0.0   161     0.0      0.0
```

### Seed 42 at update 871

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   16.5    0.0    0.0   95.0   133     0.0      5.0
gsm8k_easy     147   24.5    0.0    0.0  100.0   159     0.0      0.0
python_math    200   64.0    0.0    0.0    0.0   182     0.0      0.0
mbpp_easy       91    2.2    0.0    0.0    0.0   211     0.0      0.0
```
