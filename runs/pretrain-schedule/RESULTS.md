# Warmdown data annealing at full budget

With fixed Combo B, annealing averaged **31.06% at tail 75** and **30.29% at tail 100**, compared with 28.56% and 29.97% for the constant W2 base. At tail 75, the changes in Arithmetic and Python Math were +11.00 and -3.00 percentage points.

Reducing the tail initial LR fraction from 0.8 to 0.4 gave a **33.20%** mean at tail 75 on the same annealed parents. Each base arm used one pretraining seed.

W11 uses the W2 d12 model and corpus. The first 5,233 updates sample 20/40/40 FineWeb/FineMath/CodeParrot. The final 1,744 updates sample 0/60/40, starting at the warmdown boundary. The source quotas reset at the transition and the corpus iterators and packing buffer continue. The packer can crop source documents, so the weights apply to fetched BPE tokens.

Kuma pretraining job `5230032` used four L40S GPUs. Combo B array `5231992` maps tasks 0, 1 and 2 to SFT seeds 1, 2 and 42. The base uses seed 42. W2's constant 20/40/40 base is job `5229533_0`. The matched Combo B evaluation is array `5230260`.

## Context feasibility

The 638 released prompts use 12–290 tokens with the fixed tokenizer and chat template. A 512-token model would cap generation at 222–500 tokens for those prompts. The 512-context arm was skipped. The longest prompt and full official completion allowance use 802 positions.

## Training ledger

The comparison uses 6,977 pretraining updates of 524,288 positions and a 1,742-update double-pass parent at 98,304 positions per update. Each tail starts with a fresh optimizer and uses the unchanged Combo B mixture and 150-update LR schedule, stopping at 100. The additional lower-LR readout starts at 0.4 of the same base learning rates, uses the same parents and schedule horizon, and stops at 75. The table gives the FLOP totals checked against every completed checkpoint ledger.

| Tail update | Pretraining FLOPs | Parent SFT FLOPs | Tail SFT FLOPs | Total FLOPs |
|---|---:|---:|---:|---:|
| 75 | 2.830716988e+18 | 1.325186951e+17 | 5.705454728e+15 | 2.968941137e+18 |
| 100 | 2.830716988e+18 | 1.325186951e+17 | 7.607272971e+15 | 2.970842956e+18 |

All planned stages charge zero RL and data-selection FLOPs.

## Official validation scores

| Base | Tail | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anneal | 75 | 1 | 31.4366% | 83/200 | 43/147 | 99/200 | 5/91 |
| Anneal | 75 | 2 | 30.5020% | 59/200 | 45/147 | 115/200 | 4/91 |
| Anneal | 75 | 42 | 31.2476% | 83/200 | 46/147 | 100/200 | 2/91 |
| Anneal | 100 | 1 | 30.3726% | 62/200 | 51/147 | 105/200 | 3/91 |
| Anneal | 100 | 2 | 27.1183% | 40/200 | 52/147 | 104/200 | 1/91 |
| Anneal | 100 | 42 | 33.3857% | 77/200 | 38/147 | 123/200 | 7/91 |
| Anneal LR 0.4 | 75 | 1 | 29.2316% | 60/200 | 44/147 | 103/200 | 5/91 |
| Anneal LR 0.4 | 75 | 2 | 32.5862% | 80/200 | 38/147 | 118/200 | 5/91 |
| Anneal LR 0.4 | 75 | 42 | 37.7870% | 106/200 | 53/147 | 111/200 | 6/91 |
| W2 constant | 75 | 1 | 26.6909% | 37/200 | 37/147 | 113/200 | 6/91 |
| W2 constant | 75 | 2 | 29.0979% | 53/200 | 46/147 | 115/200 | 1/91 |
| W2 constant | 75 | 42 | 29.8929% | 69/200 | 47/147 | 104/200 | 1/91 |
| W2 constant | 100 | 1 | 34.0878% | 80/200 | 53/147 | 114/200 | 3/91 |
| W2 constant | 100 | 2 | 27.6676% | 42/200 | 42/147 | 120/200 | 1/91 |
| W2 constant | 100 | 42 | 28.1474% | 29/200 | 51/147 | 118/200 | 4/91 |
| FineWeb only | 75 | 1 | 29.2577% | 55/200 | 44/147 | 117/200 | 1/91 |
| FineWeb only | 75 | 2 | 28.9235% | 53/200 | 51/147 | 109/200 | 0/91 |
| FineWeb only | 75 | 42 | 27.8624% | 42/200 | 43/147 | 118/200 | 2/91 |
| FineWeb only | 100 | 1 | 33.4685% | 74/200 | 52/147 | 123/200 | 0/91 |
| FineWeb only | 100 | 2 | 32.3275% | 80/200 | 45/147 | 113/200 | 2/91 |
| FineWeb only | 100 | 42 | 25.0528% | 29/200 | 45/147 | 108/200 | 1/91 |

| Base | Tail | Mean official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|---:|
| Anneal | 75 | 31.06% | 37.50% | 30.39% | 52.33% | 4.03% |
| Anneal | 100 | 30.29% | 29.83% | 31.97% | 55.33% | 4.03% |
| Anneal LR 0.4 | 75 | 33.20% | 41.00% | 30.61% | 55.33% | 5.86% |
| W2 constant | 75 | 28.56% | 26.50% | 29.48% | 55.33% | 2.93% |
| W2 constant | 100 | 29.97% | 25.17% | 33.11% | 58.67% | 2.93% |
| FineWeb only | 75 | 28.68% | 25.00% | 31.29% | 57.33% | 1.10% |
| FineWeb only | 100 | 30.28% | 30.50% | 32.20% | 57.33% | 1.10% |

## Paired differences

A matched W2 contrast measures the warmdown mixture change. The FineWeb-only reference also changes the mixture across the pretraining run. The lower-LR comparison against W2 changes the pretraining mixture and the tail initial LR. The lower-LR comparison against Anneal holds the parent fixed. The item interval resamples IDs within each subset with the same draw across seeds. The paired t interval uses three SFT seeds and keeps validation items fixed. Neither interval measures pretraining-seed variance.

| Base | Reference | Tail | Mean delta (pp) | Paired item 95% CI | Paired SFT seed 95% CI |
|---|---|---:|---:|---:|---:|
| Anneal | W2 constant | 75 | +2.50 | [+0.29, +4.75] | [-2.33, +7.33] |
| Anneal | W2 constant | 100 | +0.32 | [-1.89, +2.52] | [-10.95, +11.60] |
| Anneal | FineWeb only | 75 | +2.38 | [+0.21, +4.55] | [+0.10, +4.67] |
| Anneal | FineWeb only | 100 | +0.01 | [-2.16, +2.20] | [-18.09, +18.11] |
| Anneal LR 0.4 | W2 constant | 75 | +4.64 | [+2.42, +6.85] | [-2.46, +11.74] |
| Anneal LR 0.4 | Anneal | 75 | +2.14 | [+0.13, +4.17] | [-8.72, +13.00] |

The initial SFT array `5230034` exited during argument parsing. Both corrected launcher commands passed their trainer help checks. The first attempt produced no checkpoints and consumed zero training FLOPs. Kuma refused to requeue that failed array. Its scheduler records are in `first-sft-receipts.psv`.

## Base held-out bits per byte

Each source uses 10,485,760 positions at length 1,024 over four ranks. A reported difference requires matching ordered-token hashes and byte totals.

| Source | Anneal BPB | W2 constant BPB | Anneal − W2 |
|---|---:|---:|---:|
| FineWeb | 1.171380 | 1.037059 | +0.134321 |
| FineMath | 0.667709 | 0.687964 | -0.020255 |
| CodeParrot | 0.452275 | 0.463070 | -0.010795 |

## Source exposure

| Source | BPE tokens fetched before warmdown | BPE tokens fetched during warmdown |
|---|---:|---:|
| FineWeb | 1,440,135,127 | 0 |
| FineMath | 2,880,664,596 | 1,618,442,505 |
| CodeParrot | 2,880,864,212 | 1,079,585,444 |

Counts include BOS and tokens subsequently cropped by the packer. Documents buffered at the boundary can still be packed during warmdown.

Checkpoints, predictions, and aligned BPB receipts are under `/scratch/bche/cs433-pretrain-schedule-9796ab9` on Kuma.

## Scheduler receipts

```text
5230032|COMPLETED|0:0|01:58:48|kl006
5230034_0|FAILED|2:0|00:00:04|kl006
5230034_1|FAILED|2:0|00:00:04|kl006
5230034_2|FAILED|2:0|00:00:04|kl006
5231992_0|COMPLETED|0:0|00:30:51|kl011
5231992_1|COMPLETED|0:0|00:30:09|kl013
5231992_2|COMPLETED|0:0|00:30:39|kl014
```
