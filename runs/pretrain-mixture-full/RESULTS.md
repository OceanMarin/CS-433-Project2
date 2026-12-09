# Full-budget d12 pretraining mixture

**60/40/0 FineWeb/FineMath/CodeParrot scored the highest three-seed mean, 32.98% at Combo B tail update 75.** It exceeded the matched-checkpoint FineWeb reference by **4.30 pp** and W2's **20/40/40** base by **4.42 pp**. It also ranked first at update 100 with **30.94%**. All eight Slurm tasks completed with exit code `0:0`.

At update 75, the gain over FineWeb came primarily from Arithmetic (+15.50 pp), with GSM8K Easy +0.68 pp, Python Math +1.00 pp and MBPP Easy unchanged. The paired 95% item interval for the official-score difference was [+2.03, +6.50] pp and the paired SFT-seed interval was [+1.19, +7.40] pp. The difference from 40/40/20 was +0.64 pp, with both intervals spanning zero.

At update 100, replacing 20 percentage points of FineWeb with CodeParrot at a fixed 40% FineMath share raised MBPP Easy by 2.56 pp and GSM8K Easy by 4.54 pp versus 60/40/0. Python Math improved by 0.67 pp, Arithmetic fell by 13.33 pp, and the official mean fell by 1.39 pp. The official mean difference intervals span zero. CodeParrot BPB improved from 1.075826 to 0.544012 with 20% CodeParrot and to 0.463071 with 40%. The held-out CodeParrot ranking therefore differed from the official validation ranking.

Both newly trained bases averaged higher at update 75 than at update 100. The historical FineWeb and W2 bases averaged higher at update 100. The comparison uses two tail checkpoints and three SFT seeds per base. Each mixture has one pretraining seed, so these intervals condition on the trained bases.

## Experimental design

The 60/40/0 arm follows the FineMath substitution that improved both initialization seeds in the earlier 1e18-FLOP diagnostic. The 40/40/20 arm sits halfway between 60/40/0 and W2's 20/40/40 mixture. These three arms hold FineMath at 40% while replacing FineWeb with increasing shares of CodeParrot. The historical diagnostic used a different SFT recipe. [Earlier seed check](../pretraining-seedcheck/RESULTS.md)

| Arm | FineWeb / FineMath / CodeParrot | Projected FineMath passes | Projected CodeParrot passes |
|---|---|---:|---:|
| fm40 | 60/40/0 | 2.21 | — |
| cp20 | 40/40/20 | 2.21 | 1.02 |
| W2 d12 | 20/40/40 | 2.21 | 2.04 |

The pass estimates scale W2's preflight estimates by nominal mixture share. The crop-and-pack loader mixes by raw tokens, so the training logs and cursor epochs document actual repetition. Both arms reuse W2's standard builds of 4 FineWeb, 10 FineMath and 8 CodeParrot input shards. [W2 data receipt](../fullbudget-pretrain/data-evidence/inputs.json)

Each W9 arm uses d12 from random initialization for 6,977 updates at a global batch of 512 × 1,024 positions, full attention, a 0.25 warmdown ratio and four L40S GPUs. It saves model weights and four optimizer shards every 1,000 updates and at the final update. The FineWeb-only reference uses the pre-existing full-budget base with its historical 0.65 warmdown ratio. The three 40%-FineMath arms are the matched mixture contrast.

Combo B runs on one L40S per seed with seeds 1, 2 and 42. The parent uses `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` on the 2,220-update schedule and targets the loader's reference stop after 1,742 updates. The tail starts with a fresh optimizer and runs `gsm8k:16,mbpp:8,tinygsm:0.125` for 100 updates on the 150-update schedule. Official validation covers steps 75 and 100. [Combo B reference](../sft-combo/RESULTS.md)

## Compute and reference

| Checkpoint | Pretraining FLOPs | SFT FLOPs | Total FLOPs | FineWeb reference mean |
|---|---:|---:|---:|---:|
| Tail 75 | 2.830716987531854e18 | 1.382241498767032e17 | 2.968941137408557e18 | 28.68% |
| Tail 100 | 2.830716987531854e18 | 1.401259681193656e17 | 2.970842955651220e18 | 30.28% |

Every parent completed exactly 1,742 optimizer updates. The preflight computed an upper bound of 2,999,978,811,128,807,424 training FLOPs by allowing up to 2,125 parent updates and reserving 100 tail updates. It matched W2's d12 planner, shared tokenizer and source fingerprints. The course-file checksum check passed. The recipe uses zero RL and model-based data selection FLOPs.

## Kuma receipts

| Stage | Slurm array | Mapping |
|---|---|---|
| Pretraining and three-source BPB | `5230027` | `_0` fm40, `_1` cp20 |
| Combo B and official evaluation | `5230030` | `_0–_2` fm40 and `_3–_5` cp20, each in seed order 1, 2, 42 |

Scratch root, checkpoints and job logs are under `/scratch/bche/cs433-pretrain-mixture-full-b151a71/`. The collection script verified ledger lineage, evaluation configuration, all 638 prediction IDs per checkpoint, and matching ordered BPB sample digests across all four bases. Both pretraining tasks replayed the two control BPB evaluations and produced the same reported values. For reruns, the local runner assigns both controls to fm40 and gives concurrent report writers distinct temporary files. The exact job scripts are preserved in Kuma's `runner-verified.tar.gz` and identified by the [run source checksums](evidence/source.sha256).

The [base receipts](evidence/train-receipts.psv), [SFT receipts](evidence/sft-receipts.psv), [base metadata and BPB statistics](evidence/pretrain-evidence.tar.gz), and [evaluation ledgers, receipts and predictions](evidence/evaluation-evidence.tar.gz) are archived with this report. The historical FineWeb and W2 evaluation records come from [Combo B](../sft-combo/RESULTS.md) and [W2 base selection](../base-selection/RESULTS.md).

## Official validation and compute ledgers

The suite has 638 items. It weights the four subset accuracies equally. RL and data-selection FLOPs are zero.

| FineWeb/FineMath/CodeParrot | Tail step | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60/40/0 | 75 | 1 | 32.62% | 37.50% | 35.37% | 56.50% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 60/40/0 | 75 | 2 | 32.73% | 35.00% | 36.73% | 57.00% | 2.20% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 60/40/0 | 75 | 42 | 33.58% | 49.00% | 23.81% | 61.50% | 0.00% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 60/40/0 | 75 | Mean | 32.98% | 40.50% | 31.97% | 58.33% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 60/40/0 | 100 | 1 | 30.58% | 30.50% | 30.61% | 59.00% | 2.20% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 60/40/0 | 100 | 2 | 31.27% | 37.00% | 31.97% | 55.00% | 1.10% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 60/40/0 | 100 | 42 | 30.98% | 39.00% | 23.81% | 60.00% | 1.10% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 60/40/0 | 100 | Mean | 30.94% | 35.50% | 28.80% | 58.00% | 1.47% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 40/40/20 | 75 | 1 | 31.95% | 37.00% | 31.29% | 59.50% | 0.00% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 40/40/20 | 75 | 2 | 31.35% | 38.00% | 31.29% | 55.00% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 40/40/20 | 75 | 42 | 33.72% | 36.50% | 34.69% | 61.50% | 2.20% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 40/40/20 | 75 | Mean | 32.34% | 37.17% | 32.43% | 58.67% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 40/40/20 | 100 | 1 | 30.05% | 20.00% | 30.61% | 63.00% | 6.59% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 40/40/20 | 100 | 2 | 27.34% | 18.00% | 32.65% | 56.50% | 2.20% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 40/40/20 | 100 | 42 | 31.26% | 28.50% | 36.73% | 56.50% | 3.30% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 40/40/20 | 100 | Mean | 29.55% | 22.17% | 33.33% | 58.67% | 4.03% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 100/0/0 | 75 | 1 | 29.26% | 27.50% | 29.93% | 58.50% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 100/0/0 | 75 | 2 | 28.92% | 26.50% | 34.69% | 54.50% | 0.00% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 100/0/0 | 75 | 42 | 27.86% | 21.00% | 29.25% | 59.00% | 2.20% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 100/0/0 | 75 | Mean | 28.68% | 25.00% | 31.29% | 57.33% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 100/0/0 | 100 | 1 | 33.47% | 37.00% | 35.37% | 61.50% | 0.00% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 100/0/0 | 100 | 2 | 32.33% | 40.00% | 30.61% | 56.50% | 2.20% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 100/0/0 | 100 | 42 | 25.05% | 14.50% | 30.61% | 54.00% | 1.10% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 100/0/0 | 100 | Mean | 30.28% | 30.50% | 32.20% | 57.33% | 1.10% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 20/40/40 | 75 | 1 | 26.69% | 18.50% | 25.17% | 56.50% | 6.59% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 20/40/40 | 75 | 2 | 29.10% | 26.50% | 31.29% | 57.50% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 20/40/40 | 75 | 42 | 29.89% | 34.50% | 31.97% | 52.00% | 1.10% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 20/40/40 | 75 | Mean | 28.56% | 26.50% | 29.48% | 55.33% | 2.93% | 2.830716987532e+18 | 1.382241498767e+17 | 2.968941137409e+18 |
| 20/40/40 | 100 | 1 | 34.09% | 40.00% | 36.05% | 57.00% | 3.30% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 20/40/40 | 100 | 2 | 27.67% | 21.00% | 28.57% | 60.00% | 1.10% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 20/40/40 | 100 | 42 | 28.15% | 14.50% | 34.69% | 59.00% | 4.40% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |
| 20/40/40 | 100 | Mean | 29.97% | 25.17% | 33.11% | 58.67% | 2.93% | 2.830716987532e+18 | 1.401259681194e+17 | 2.970842955651e+18 |

## Held-out pretraining BPB

Each cell uses the same 10,485,760 ordered token positions within its source. SHA-256 verifies the order. The loader can cycle through the 2,000 held-out documents, so the position count includes replays.

| FineWeb/FineMath/CodeParrot | FineWeb BPB | FineMath BPB | CodeParrot BPB |
|---|---:|---:|---:|
| 60/40/0 | 0.994127 | 0.719388 | 1.075826 |
| 40/40/20 | 1.007537 | 0.705794 | 0.544012 |
| 100/0/0 | 0.968980 | 1.397453 | 1.482332 |
| 20/40/40 | 1.037056 | 0.687964 | 0.463071 |

## Final pretraining loader cursors

Each epoch is one-based. An epoch of 3 indicates that the loader began its third traversal. The counters record source reads, which include documents buffered ahead of packing.

| FineWeb/FineMath/CodeParrot | FineWeb epoch | FineMath epoch | CodeParrot epoch |
|---|---:|---:|---:|
| 60/40/0 | 2 | 2 | — |
| 40/40/20 | 2 | 2 | 1 |

## Paired changes in percentage points

The 95% item interval resamples matching item IDs within subsets across all observed checkpoints. The 95% seed interval is a paired t interval over the three SFT seeds on this validation set. Each mixture has one pretraining seed.

| Contrast | Tail step | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 60/40/0 − 100/0/0 | 75 | +4.30 | [+2.03, +6.50] | [+1.19, +7.40] | +15.50 | +0.68 | +1.00 | +0.00 |
| 60/40/0 − 100/0/0 | 100 | +0.66 | [-1.49, +2.81] | [-10.90, +12.21] | +5.00 | -3.40 | +0.67 | +0.37 |
| 40/40/20 − 100/0/0 | 75 | +3.66 | [+1.54, +5.77] | [-1.09, +8.41] | +12.17 | +1.13 | +1.33 | +0.00 |
| 40/40/20 − 100/0/0 | 100 | -0.73 | [-2.94, +1.49] | [-15.79, +14.32] | -8.33 | +1.13 | +1.33 | +2.93 |
| 40/40/20 − 60/40/0 | 75 | -0.64 | [-2.77, +1.50] | [-2.54, +1.27] | -3.33 | +0.45 | +0.33 | +0.00 |
| 40/40/20 − 60/40/0 | 100 | -1.39 | [-3.52, +0.70] | [-6.94, +4.16] | -13.33 | +4.54 | +0.67 | +2.56 |
| 60/40/0 − 20/40/40 | 75 | +4.42 | [+2.19, +6.70] | [+1.16, +7.67] | +14.00 | +2.49 | +3.00 | -1.83 |
| 60/40/0 − 20/40/40 | 100 | +0.97 | [-1.26, +3.23] | [-8.72, +10.67] | +10.33 | -4.31 | -0.67 | -1.47 |
| 40/40/20 − 20/40/40 | 75 | +3.78 | [+1.64, +5.96] | [+0.04, +7.52] | +10.67 | +2.95 | +3.33 | -1.83 |
| 40/40/20 − 20/40/40 | 100 | -0.42 | [-2.54, +1.80] | [-9.30, +8.46] | -3.00 | +0.23 | +0.00 | +1.10 |
| 20/40/40 − 100/0/0 | 75 | -0.12 | [-2.21, +1.99] | [-5.87, +5.62] | +1.50 | -1.81 | -2.00 | +1.83 |
| 20/40/40 − 100/0/0 | 100 | -0.32 | [-2.65, +2.07] | [-10.15, +9.52] | -5.33 | +0.91 | +1.33 | +1.83 |
