# Full-budget FineWeb bases with Marin's sl192 SFT

The 6,977-update FineWeb base scored **26.7969%** after sl192. Its score changed by +4.095 percentage points versus the 2,457-update FineWeb sl192 run and by +1.045 points versus the strongest listed reference at 25.7518%. The 6,857-update check scored **22.0818%**.

All scores cover the same 638 official public-validation items. The official score weights the four subset accuracies equally.

| Base | Slurm task | Official score | Arithmetic | GSM8K easy | Python math | MBPP easy |
|---|---|---:|---:|---:|---:|---:|
| FineWeb 6,977 | `5229307_0` | 26.7969% | 33/200 (16.50%) | 36/147 (24.49%) | 128/200 (64.00%) | 2/91 (2.20%) |
| FineWeb 6,857 | `5229307_1` | 22.0818% | 14/200 (7.00%) | 34/147 (23.13%) | 112/200 (56.00%) | 2/91 (2.20%) |

## Training FLOPs

| Base | SFT updates | SFT positions | Pretraining FLOPs | SFT FLOPs | Total FLOPs | Share of cap |
|---|---:|---:|---:|---:|---:|---:|
| FineWeb 6,977 | 871 | 85,622,784 | 2.830716987531854e+18 | 6.625934757435802e+16 | 2.896976335106212e+18 | 96.566% |
| FineWeb 6,857 | 871 | 85,622,784 | 2.782030440519696e+18 | 6.625934757435802e+16 | 2.848289788094054e+18 | 94.943% |

Both runs consumed one pass through the mixture and stopped at 871 updates.

Both ledgers contain pretraining and SFT with zero RL FLOPs. The 1,120-update cap projected totals of 2.91591844e+18 and 2.8672319e+18 FLOPs in table order, both within the 3.0e18 cap.

## Comparisons with the frozen-base ranking

| Reference | Official score | Slurm task | 6,977 minus reference, pp [95% interval] | 6,857 minus reference, pp [95% interval] |
|---|---:|---|---:|---:|
| FineWeb (2,394 updates) | 25.7518% | `5226975_1` | +1.045 [-2.135, +4.250] | -3.670 [-6.836, -0.529] |
| 20/40/40, cooldown 0.25 | 25.6371% | `5226975_0` | +1.160 [-2.021, +4.385] | -3.555 [-6.666, -0.475] |
| 60/40/0, pretraining matrix LR 0.02 | 25.4917% | `5227196_1` | +1.305 [-2.020, +4.635] | -3.410 [-6.656, -0.135] |
| 60/40/0, pretraining matrix LR 0.01 | 22.8623% | `5227210_0` | +3.935 [+1.119, +6.740] | -0.781 [-3.481, +1.945] |
| FineWeb (2,457 updates) | 22.7024% | `5227196_2` | +4.095 [+1.035, +7.209] | -0.621 [-3.471, +2.220] |

The paired interval for the 6,977 base against the strongest reference includes zero.

The direct 6,977 minus 6,857 comparison was **+4.715 [+1.740, +7.705] pp**. The 20,000 paired resamples match predictions by problem ID and resample within each subset. The intervals condition on the saved checkpoints. Both new runs used seed 42, so the 6,857 arm checks sensitivity to the base checkpoint. It provides no independent estimate of repeated-seed variance.

## Why the old full-budget score was low

The old 6,977/417 run (`5188585_417`) scored 6.6702% versus 9.6600% at 2,457/147 (`5184157_147`). Python math fell from 59/200 to 31/200, contributing −3.50 pp by itself. Arithmetic and MBPP were unchanged, and GSM8K rose from 8 to 11 correct. The longer base improved held-out FineWeb BPB from 1.007628 to 0.968980 with the same data fingerprint and recorded evaluation geometry. The old SFT log confirms loaded optimizer state and reset LRs. Both old runs inherited matrix LR 0.02 and used `init_lr_frac=0.8`, giving a nominal initial Muon rate of 0.016 before shape scaling. The old 417-update run finished in its fifth pass through a smaller 1,024-token mixture with SmolTalk. sl192 also changes the context, data mixture, number of updates, and optimizer state, so the replay measures their combined effect. It cannot identify which change produced any gain.

| Base | Old SFT | sl192 | Change, pp [paired 95% interval] |
|---|---:|---:|---:|
| FineWeb 6,977 | 6.6702% | 26.7969% | +20.127 [+17.086, +23.178] |
| FineWeb 6,857 | 6.5902% | 22.0818% | +15.492 [+12.580, +18.442] |

## Recipe and receipts

The runner reuses team commit `9796ab994331a7eabc27792091aedb5c76e2dd2d` and its prebuilt, decontaminated catalog SFT sources. Both runs used one L40S, seed 42, a fresh optimizer, and `gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`. Each update used 16 microbatches of 32 sequences × 192 positions, for 98,304 positions per update. The ledger charges dense positions at the d12 context-1,024 estimate of 773,851,824 FLOPs per position. The runner verifies the final checkpoint, the four SFT fingerprints, the official evaluation configuration, and all public-validation IDs. Source hashes for the 23 protected files matched course base commit `a5c7c4a` on Kuma.

Kuma experiment directory `/scratch/bche/cs433-fullbudget-sl192-9796ab9`. The `runner/` directory contains the launch and verification scripts. `job-receipts.psv` records array `5229307`, `nanochat/results/` holds official metrics and predictions, and `nanochat/chatsft_checkpoints/` holds the checkpoints. `results.sha256` inventories the compact receipts. Reference scores come from [the frozen-base ranking](../pretraining-cooldown/marin-integration/ranking/RANKING.md).

## `analyze.py` output

### FineWeb 6,977

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   16.5    0.0    0.0   95.0   133     0.0      5.0
gsm8k_easy     147   24.5    0.0    0.0  100.0   159     0.0      0.0
python_math    200   64.0    0.0    0.0    0.0   182     0.0      0.0
mbpp_easy       91    2.2    0.0    0.0    0.0   211     0.0      0.0
```

### FineWeb 6,857

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200    7.0    0.0    0.0   99.5   154     0.0      0.5
gsm8k_easy     147   23.1    0.0    0.0  100.0   170     0.0      0.0
python_math    200   56.0    3.5    0.0    0.0   186     0.0      0.0
mbpp_easy       91    2.2    0.0    0.0    0.0   224     0.0      0.0
```
