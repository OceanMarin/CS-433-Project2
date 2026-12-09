# Final SFT recipe search on the mixed d14 checkpoint

**Lowering the tail initial LR fraction to 0.4 and using update 75 gave the highest three-seed mean, 39.55%, at 2.997140529630413e18 training FLOPs.** It gained **+4.44 percentage points** over the same-step Combo B control, with a paired item 95% interval of **[+2.39, +6.51]** and a paired seed interval of **[+0.91, +7.98]**. At update 100, the gain was **+0.22 points**. The lower-parent-LR and Magicoder arms scored **31.60%** and **37.03%** at update 100, versus **38.10%** for Combo B.

## Fixed protocol and interventions

| Arm | Parent initial LR fraction | Parent mixture change | Tail initial LR fraction |
|---|---:|---|---:|
| Combo B | 0.8 | Original double-pass mixture | 0.8 |
| Parent LR | 0.4 | Original double-pass mixture | 0.8 |
| Broad Magicoder | 0.8 | Add `magicoder_broad:72.75122349102773` | 0.8 |
| Tail LR | 0.8 | Reuse each exact Combo B parent | 0.4 |

The base is W2's 4,737-update, 20/40/40 FineWeb/FineMath/CodeParrot d14 checkpoint. Every arm uses 192-position rows, 98,304 positions per optimizer update, fresh optimizers, and the same learning-rate schedule horizons of 2,220 for the parent and 150 for the tail. The parent stops at 1,416 updates, and the tail stops at 100. Both stages use the same nominal optimizer rates as their Combo B equivalents before applying the initial learning-rate fraction. The tail mixture is `gsm8k:16,mbpp:8,tinygsm:0.125`. The broad Magicoder arm reuses exactly the 613 built W6b training rows and its original weight. Its separate run data directory links to the existing approved catalog sources. [W6b selection and dose](../sft-code/RESULTS.md)

The complete cap is **2,999,941,072,080,076,800 training FLOPs**, including 4,737 pretraining updates. The runner verifies the model-specific cost from `estimate_flops()` and the checkpoint ledger. It evaluates the parent and tail updates 50, 75 and 100 on the official 638-item validation suite. A combined run is triggered when at least two single changes have positive three-seed mean differences at update 100, the primary endpoint. The seed and item intervals describe uncertainty separately.

To use another depth, provide its compatible Combo B control directory and optionally its base checkpoint directory to `prepare.sh` in a fresh runner root. Preflight reads architecture, update count, exact parent checkpoint lineage and budget from that base and its matched control. It derives the parent cap after reserving 100 tail updates.

## Validation scores

The four subset accuracies have equal weight in the official score. Seed scores are listed in seed order 1, 2, 42. All parents used 1,416 SFT updates.

| Arm | Checkpoint | Official mean | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Seed scores |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Combo B | parent | 34.18% | 6.89 | 35.83% | 35.37% | 61.50% | 4.03% | 26.37% / 36.76% / 39.42% |
| Combo B | 50 | 36.78% | 3.05 | 45.17% | 32.88% | 66.50% | 2.56% | 34.07% / 40.07% / 36.19% |
| Combo B | 75 | 35.11% | 2.35 | 42.17% | 31.97% | 63.00% | 3.30% | 36.02% / 32.44% / 36.86% |
| Combo B | 100 | 38.10% | 1.40 | 45.17% | 36.96% | 65.50% | 4.76% | 36.84% / 37.85% / 39.60% |
| Parent LR 0.4 | parent | 33.70% | 4.57 | 29.00% | 35.37% | 67.50% | 2.93% | 29.70% / 32.72% / 38.68% |
| Parent LR 0.4 | 50 | 38.29% | 3.02 | 55.17% | 34.47% | 59.50% | 4.03% | 35.16% / 38.52% / 41.19% |
| Parent LR 0.4 | 75 | 32.27% | 2.68 | 33.17% | 31.29% | 57.67% | 6.96% | 29.32% / 32.95% / 34.55% |
| Parent LR 0.4 | 100 | 31.60% | 2.06 | 29.33% | 32.43% | 61.33% | 3.30% | 29.65% / 33.75% / 31.40% |
| Broad Magicoder | parent | 29.67% | 6.95 | 20.83% | 33.33% | 62.33% | 2.20% | 25.76% / 37.70% / 25.56% |
| Broad Magicoder | 50 | 33.57% | 3.49 | 40.50% | 32.88% | 58.33% | 2.56% | 30.28% / 37.24% / 33.19% |
| Broad Magicoder | 75 | 36.27% | 4.21 | 52.17% | 31.97% | 58.00% | 2.93% | 31.47% / 37.98% / 39.35% |
| Broad Magicoder | 100 | 37.03% | 1.10 | 50.67% | 31.29% | 62.50% | 3.66% | 35.87% / 37.16% / 38.06% |
| Tail LR 0.4 | parent | 34.18% | 6.89 | 35.83% | 35.37% | 61.50% | 4.03% | 26.37% / 36.76% / 39.42% |
| Tail LR 0.4 | 50 | 38.04% | 3.26 | 50.17% | 34.01% | 62.83% | 5.13% | 34.77% / 41.28% / 38.05% |
| Tail LR 0.4 | 75 | 39.55% | 1.02 | 55.17% | 34.92% | 63.00% | 5.13% | 40.30% / 38.39% / 39.98% |
| Tail LR 0.4 | 100 | 38.31% | 3.10 | 52.17% | 34.69% | 62.00% | 4.40% | 34.75% / 40.36% / 39.83% |

At update 75, the lower tail LR gained 13.00 points in Arithmetic, 2.95 in GSM8K Easy and 1.83 in MBPP Easy versus the same-step control. Python Math was 63.00% in both. At update 100, its Arithmetic gain of 7.00 points coexisted with lower means on the other three subsets, leaving an overall gain of +0.22 points. Broad Magicoder accounted for around 1.8% of consumed assistant targets in the parent. At tail update 100, it gained 5.50 points on Arithmetic and scored lower on the three other subsets.

## Paired differences versus Combo B

All differences are in percentage points. The item intervals use 20,000 stratified paired resamples with the same sampled IDs across all three seeds and equal weight over the four subsets. They condition on the saved checkpoints. The seed intervals use paired t intervals with two degrees of freedom over the three differences, with validation items fixed.

| Arm | Checkpoint | Seed differences | Mean delta | Item 95% CI | Seed 95% CI |
|---|---|---|---:|---:|---:|
| Parent LR 0.4 | parent | +3.33 / −4.03 / −0.74 | −0.48 | [−2.45, +1.49] | [−9.65, +8.68] |
| Parent LR 0.4 | 50 | +1.09 / −1.55 / +5.00 | +1.51 | [−0.72, +3.72] | [−6.67, +9.70] |
| Parent LR 0.4 | 75 | −6.70 / +0.50 / −2.32 | −2.84 | [−5.05, −0.62] | [−11.86, +6.18] |
| Parent LR 0.4 | 100 | −7.19 / −4.11 / −8.20 | −6.50 | [−8.79, −4.22] | [−11.80, −1.20] |
| Broad Magicoder | parent | −0.61 / +0.94 / −13.86 | −4.51 | [−6.62, −2.39] | [−24.72, +15.70] |
| Broad Magicoder | 50 | −3.78 / −2.84 / −3.00 | −3.21 | [−5.45, −0.95] | [−4.47, −1.95] |
| Broad Magicoder | 75 | −4.55 / +5.53 / +2.49 | +1.16 | [−1.08, +3.43] | [−11.69, +14.01] |
| Broad Magicoder | 100 | −0.96 / −0.69 / −1.55 | −1.07 | [−3.27, +1.12] | [−2.15, +0.02] |
| Tail LR 0.4 | parent | +0.00 / +0.00 / +0.00 | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] |
| Tail LR 0.4 | 50 | +0.70 / +1.21 / +1.86 | +1.26 | [−0.71, +3.24] | [−0.18, +2.70] |
| Tail LR 0.4 | 75 | +4.27 / +5.94 / +3.11 | +4.44 | [+2.39, +6.51] | [+0.91, +7.98] |
| Tail LR 0.4 | 100 | −2.08 / +2.51 / +0.23 | +0.22 | [−1.92, +2.36] | [−5.49, +5.92] |

The lower-tail-LR checkpoint at update 75 scored **+1.46 pp** relative to the strongest control mean, Combo B at update 100. Individual differences were +3.46, +0.53 and +0.38 points. The item interval was **[−0.64, +3.59]** and the seed interval was **[−2.86, +5.77]**. This compares checkpoints selected by mean on the same validation suite. At the prespecified update-100 comparison, only the lower-tail-LR arm had a positive mean difference. The experiment therefore had no pair of positive changes for the combined arm.

## Stability and selection

| Arm | Max–min across tail updates 50, 75, 100 by seed (pp) | Three-seed mean trajectory max–min (pp) |
|---|---:|---:|
| Combo B | 2.77 / 7.63 / 3.41 | 2.99 |
| Parent LR 0.4 | 5.84 / 5.58 / 9.80 | 6.69 |
| Broad Magicoder | 5.59 / 0.82 / 6.16 | 3.46 |
| Tail LR 0.4 | 5.55 / 2.90 / 1.93 | 1.52 |

The **lower-tail-LR 75-update checkpoint** is the recipe candidate by mean. It scored 40.30%, 38.39% and 39.98% across the three seeds, with 1.02 pp sample seed SD. It uses **2.997140529630413e18 FLOPs**. The highest individual result was **41.28%** at `sft:t-s2:50` and **2.994339987180749e18 FLOPs**. That peak is a validation-selected checkpoint.

All nine tasks in Kuma array `5231358` completed with exit code 0. Tasks 0–2 are the lower-parent-LR arm, tasks 3–5 the Magicoder arm, and tasks 6–8 the lower-tail-LR arm. Each block is in seed order 1, 2, 42. Six parent checkpoints and 27 tail checkpoints were evaluated anew. The other rows reuse the official evaluations of the verified control parent and tail checkpoints. The terminal compute at tail 100 was **2.999941072080077e18 FLOPs** per lineage, with zero RL and data-selection FLOPs. Full per-item predictions, calculator counts, checkpoint metadata, `job-receipts.psv`, and the compact summary `results/verified-singles.json` are under `/scratch/bche/cs433-sft-final-d14-9796ab9/`. [Base Combo B control](../base-selection/RESULTS.md)
