# Frozen-base ranking under Marin SFT

| Base | Old fixed-147 score | Marin SFT score | Change in pp [paired 95% interval] | SFT updates | SFT FLOPs | Total FLOPs | Slurm |
|---|---:|---:|---:|---:|---:|---:|---|
| FineWeb pre2394 replay | — | 25.7518% | — | 871 | 6.625934757435802e+16 | 1.037555960466899e+18 | `5226975_1` |
| 20/40/40, cooldown 0.25 | 11.7051% | 25.6371% | +13.932 [+10.532, +17.413] | 871 | 6.625934757435802e+16 | 1.063116397648282e+18 | `5226975_0` |
| 60/40/0, pretrain matrix LR 0.02 | 11.3402% | 25.4917% | +14.151 [+10.805, +17.502] | 871 | 6.625934757435802e+16 | 1.063116397648282e+18 | `5227196_1` |
| 60/40/0, pretrain matrix LR 0.01 | 11.6993% | 22.8623% | +11.163 [+8.073, +14.233] | 871 | 6.625934757435802e+16 | 1.063116397648282e+18 | `5227210_0` |
| FineWeb | 9.6600% | 22.7024% | +13.042 [+10.038, +16.102] | 871 | 6.625934757435802e+16 | 1.063116397648282e+18 | `5227196_2` |

Every new evaluation covers the same 638 public items. The four 2,457-update bases have equal pretraining FLOPs. The pre2394 replay is listed for recipe context. The old fixed-147 scores used the earlier SFT data and optimizer policy.

The 0.01 pretrained arm passes `--matrix-lr 0.02` explicitly so its effective Marin SFT matrix rate matches the other arms. The other runs reach 0.02 through the recipe's inheritance rule.

The saved optimizer snapshots match across arms. The four Muon groups have initial LR 0.016 after the unchanged `init-lr-frac=0.8`, with shape multipliers 1, 1, 1, 2. The evidence file records the AdamW groups, inherited arguments and final group settings.

## Pairwise differences between Marin runs

| Comparison | Score difference in pp [paired 95% interval] |
|---|---:|
| pre2394 - cd25 | +0.115 [-3.311, +3.510] |
| pre2394 - fw60fm40-lr002 | +0.260 [-3.040, +3.526] |
| pre2394 - fw60fm40-lr001 | +2.889 [+0.029, +5.715] |
| pre2394 - fineweb | +3.049 [+0.123, +6.035] |
| cd25 - fw60fm40-lr002 | +0.145 [-3.225, +3.465] |
| cd25 - fw60fm40-lr001 | +2.775 [-0.256, +5.820] |
| cd25 - fineweb | +2.935 [-0.094, +5.955] |
| fw60fm40-lr002 - fw60fm40-lr001 | +2.629 [-0.475, +5.805] |
| fw60fm40-lr002 - fineweb | +2.789 [-0.331, +5.890] |
| fw60fm40-lr001 - fineweb | +0.160 [-2.455, +2.781] |

The 20,000 paired resamples use the four official subsets with equal weight and condition on the saved checkpoints.

## `analyze.py` results

### FineWeb pre2394 replay

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   16.0    0.0    0.0  100.0   151     0.0      0.0
gsm8k_easy     147   20.4    0.0    0.0  100.0   169     0.0      0.0
python_math    200   65.5    0.0    0.0    0.0   188     0.0      0.0
mbpp_easy       91    1.1    0.0    0.0    0.0   245     0.0      0.0
```

### 20/40/40, cooldown 0.25

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   12.5    0.0    0.0   98.5   129     0.0      1.5
gsm8k_easy     147   29.3    0.0    0.0  100.0   165     0.0      0.0
python_math    200   57.5    0.0    0.0    0.0   184     0.0      0.0
mbpp_easy       91    3.3    0.0    0.0    1.1   182     0.0      0.0
```

### 60/40/0, pretrain matrix LR 0.02

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   14.5    0.0    0.0  100.0   148     0.0      0.0
gsm8k_easy     147   25.2    0.0    0.0  100.0   165     0.0      0.0
python_math    200   59.0    0.0    0.0    0.0   204     0.0      0.0
mbpp_easy       91    3.3    0.0    0.0    0.0   190     0.0      0.0
```

### 60/40/0, pretrain matrix LR 0.01

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200    4.5    0.0    0.0  100.0   145     0.0      0.0
gsm8k_easy     147   25.9    0.0    0.0  100.0   160     0.0      0.0
python_math    200   60.0    0.0    0.0    0.0   185     0.0      0.0
mbpp_easy       91    1.1    0.0    0.0    2.2   242     0.0      0.0
```

### FineWeb

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200    8.5    0.0    0.0  100.0    83     0.0      0.0
gsm8k_easy     147   23.8    0.0    0.0  100.0   169     0.0      0.0
python_math    200   58.5    0.0    0.0    0.0   183     0.0      0.0
mbpp_easy       91    0.0    1.1    0.0    0.0   184     0.0      0.0
```
