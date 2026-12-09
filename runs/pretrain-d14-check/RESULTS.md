# Full-budget d14 pretraining seed and mixture check

**W2's d14 20/40/40 seed-42 base had the highest three-seed mean at all three tail checkpoints.** At tail 75, W2 scored 39.55%, the same-mixture seed-123 repeat scored 36.18%, and the 60/40/0 seed-42 base scored 31.97%. At tail 100, the corresponding means were 38.31%, 36.25%, and 33.51%. All eight tasks completed with exit code `0:0`.

Changing only initialization at 20/40/40 lowered the tail-75 mean by **3.38 percentage points**, with a paired item interval of [−5.53, −1.20] and a paired SFT-seed interval of [−5.26, −1.49]. The seed-123 base had slightly lower BPB on all three corpora, with differences below 0.003. The downstream score moved by several points despite closely matched held-out losses.

At seed 42, replacing CodeParrot with FineWeb lowered the official mean at all three tail checkpoints. The tail-75 gap was **−7.59 pp**, led by **−26.00 pp on Arithmetic**. At that checkpoint the paired item interval was [−9.87, −5.26] and the SFT-seed interval was [−15.37, +0.20]. At tail 100 the gap was **−4.80 pp**, with both intervals below zero. This is one matched-seed mixture comparison and one pretraining-seed repeat. The results support retaining the tested W2 checkpoint and leave mixture-by-initialization variability unmeasured.

## Matched comparisons

| Base | FineWeb / FineMath / CodeParrot | Initialization seed | Pretraining task |
|---|---|---:|---|
| W2 control | 20/40/40 | 42 | `5229533_1` |
| mixed-s123 | 20/40/40 | 123 | `5232099_0` |
| fm40 | 60/40/0 | 42 | `5232099_1` |

The 20/40/40 repeat changes model initialization and restores the original CPU and rank-local GPU random number streams before training. Its audit records parameter and RNG digests, first-batch digest and cursor, and post-update parameter digest across four ranks. The checkpoint verifier compares the saved data cursors with W2. The 60/40/0 base uses the default initializer and changes the mixture at seed 42. Both use d14, full attention, 4,737 steps of 512 × 1,024 positions, warmdown 0.25, four L40S GPUs and W2's exact corpus builds. They save weights and four optimizer shards every 1,000 updates and at 4,737.

Each base supplies SFT seeds 1, 2 and 42. The parent uses 1,416 updates from the double-pass mixture on its 2,220-step schedule with initial LR fraction 0.8. The tail uses `gsm8k:16,mbpp:8,tinygsm:0.125`, a fresh optimizer and initial LR fraction 0.4 for 100 updates on the 150-step schedule. The official 638-item suite scores updates 50, 75 and 100. The W2 reference uses this exact SFT recipe and scores 38.04%, 39.55% and 38.31% at those checkpoints. [Final SFT reference](../sft-final-d14/RESULTS.md)

The model preflight derives 1,139,543,640 FLOPs per position and 2,830,116,177,932,451,840 pretraining FLOPs. The 100-update tail brings the expected total to 2,999,941,072,080,076,800 FLOPs, with zero RL or model-based data-selection FLOPs. SFT uses 98,304 positions per update. SHA-256 checks passed for the protected course files and reference SFT runner.

The common FineWeb, FineMath and CodeParrot held-outs use 10,485,760 positions per source and four ranks. The runner checks the ordered input and target token hashes across both new bases and W2. Scratch outputs are under `/scratch/bche/cs433-pretrain-d14-check-e7eaaba/`.

## Receipts and evidence

Array `5232099` ran the two pretraining arms and array `5232101` ran the six SFT jobs. Tasks 0–2 used the seed-123 base and tasks 3–5 used 60/40/0, each in SFT seed order 1, 2, 42. After SSH access returned, the collection script independently rebuilt the report from the checkpoint metadata and saved predictions. It verified the exact lineage, evaluation configuration, per-item scores and shared BPB digests.

See the [pretraining receipts](evidence/train-receipts.psv), [SFT receipts](evidence/sft-receipts.psv), [source checksums](evidence/source.sha256), [base metadata, BPB and initialization audits](evidence/pretrain-evidence.tar.gz), and [evaluation metadata and per-item predictions](evidence/evaluation-evidence.tar.gz).

## Official validation and compute ledgers

The suite has 638 items. It weights the four subset accuracies equally. RL and data-selection FLOPs are zero.

| FineWeb/FineMath/CodeParrot | Tail step | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20/40/40 seed 123 | 50 | 1 | 35.05% | 47.00% | 34.01% | 57.00% | 2.20% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 123 | 50 | 2 | 36.34% | 48.00% | 29.25% | 67.00% | 1.10% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 123 | 50 | 42 | 37.51% | 48.00% | 32.65% | 65.00% | 4.40% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 123 | 50 | Mean | 36.30% | 47.67% | 31.97% | 63.00% | 2.56% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 123 | 75 | 1 | 37.79% | 59.50% | 31.97% | 57.50% | 2.20% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 123 | 75 | 2 | 34.52% | 38.00% | 35.37% | 62.50% | 2.20% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 123 | 75 | 42 | 36.22% | 54.00% | 28.57% | 59.00% | 3.30% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 123 | 75 | Mean | 36.18% | 50.50% | 31.97% | 59.67% | 2.56% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 123 | 100 | 1 | 36.99% | 50.50% | 35.37% | 61.00% | 1.10% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 20/40/40 seed 123 | 100 | 2 | 33.86% | 33.50% | 36.73% | 63.00% | 2.20% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 20/40/40 seed 123 | 100 | 42 | 37.89% | 49.50% | 32.65% | 65.00% | 4.40% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 20/40/40 seed 123 | 100 | Mean | 36.25% | 44.50% | 34.92% | 63.00% | 2.56% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 60/40/0 seed 42 | 50 | 1 | 30.85% | 21.50% | 34.01% | 63.50% | 4.40% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 60/40/0 seed 42 | 50 | 2 | 39.55% | 44.50% | 37.41% | 73.00% | 3.30% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 60/40/0 seed 42 | 50 | 42 | 33.82% | 35.50% | 34.69% | 64.00% | 1.10% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 60/40/0 seed 42 | 50 | Mean | 34.74% | 33.83% | 35.37% | 66.83% | 2.93% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 60/40/0 seed 42 | 75 | 1 | 29.09% | 19.00% | 31.97% | 61.00% | 4.40% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 60/40/0 seed 42 | 75 | 2 | 32.57% | 34.00% | 28.57% | 65.50% | 2.20% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 60/40/0 seed 42 | 75 | 42 | 34.24% | 34.50% | 38.78% | 61.50% | 2.20% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 60/40/0 seed 42 | 75 | Mean | 31.97% | 29.17% | 33.11% | 62.67% | 2.93% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 60/40/0 seed 42 | 100 | 1 | 29.61% | 17.50% | 32.65% | 65.00% | 3.30% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 60/40/0 seed 42 | 100 | 2 | 36.17% | 39.00% | 35.37% | 67.00% | 3.30% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 60/40/0 seed 42 | 100 | 42 | 34.75% | 45.50% | 34.01% | 59.50% | 0.00% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 60/40/0 seed 42 | 100 | Mean | 33.51% | 34.00% | 34.01% | 63.83% | 2.20% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 20/40/40 seed 42 (W2) | 50 | 1 | 34.77% | 44.00% | 31.29% | 60.50% | 3.30% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 42 (W2) | 50 | 2 | 41.28% | 60.00% | 36.73% | 64.00% | 4.40% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 42 (W2) | 50 | 42 | 38.05% | 46.50% | 34.01% | 64.00% | 7.69% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 42 (W2) | 50 | Mean | 38.04% | 50.17% | 34.01% | 62.83% | 5.13% | 2.830116177932e+18 | 1.642238092483e+17 | 2.994339987181e+18 |
| 20/40/40 seed 42 (W2) | 75 | 1 | 40.30% | 56.50% | 34.69% | 64.50% | 5.49% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 42 (W2) | 75 | 2 | 38.39% | 55.50% | 32.65% | 61.00% | 4.40% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 42 (W2) | 75 | 42 | 39.98% | 53.50% | 37.41% | 63.50% | 5.49% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 42 (W2) | 75 | Mean | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% | 2.830116177932e+18 | 1.670243516980e+17 | 2.997140529630e+18 |
| 20/40/40 seed 42 (W2) | 100 | 1 | 34.75% | 37.50% | 34.01% | 62.00% | 5.49% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 20/40/40 seed 42 (W2) | 100 | 2 | 40.36% | 59.50% | 36.05% | 61.50% | 4.40% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 20/40/40 seed 42 (W2) | 100 | 42 | 39.83% | 59.50% | 34.01% | 62.50% | 3.30% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |
| 20/40/40 seed 42 (W2) | 100 | Mean | 38.31% | 52.17% | 34.69% | 62.00% | 4.40% | 2.830116177932e+18 | 1.698248941476e+17 | 2.999941072080e+18 |

## Held-out pretraining BPB

Each cell uses the same 10,485,760 ordered token positions within its source. SHA-256 verifies the order. The loader can cycle through the 2,000 held-out documents, so the position count includes replays.

| FineWeb/FineMath/CodeParrot | FineWeb BPB | FineMath BPB | CodeParrot BPB |
|---|---:|---:|---:|
| 20/40/40 seed 123 | 1.026930 | 0.681029 | 0.443375 |
| 60/40/0 seed 42 | 0.985434 | 0.710034 | 1.069113 |
| 20/40/40 seed 42 (W2) | 1.029535 | 0.681865 | 0.443802 |

## Final pretraining loader cursors

Each epoch is one-based. An epoch of 3 indicates that the loader began its third traversal. The counters record source reads, which include documents buffered ahead of packing.

| FineWeb/FineMath/CodeParrot | FineWeb epoch | FineMath epoch | CodeParrot epoch |
|---|---:|---:|---:|
| 20/40/40 seed 123 | 1 | 2 | 2 |
| 60/40/0 seed 42 | 1 | 1 | — |

## Paired changes in percentage points

The 95% item interval resamples matching item IDs within subsets across all observed checkpoints. The 95% seed interval is a paired t interval over the three SFT seeds on this validation set. The seed interval measures SFT-seed variability conditional on each base. The repeated 20/40/40 base gives one observed pretraining-seed contrast.

| Contrast | Tail step | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 20/40/40 seed 123 − 20/40/40 seed 42 (W2) | 50 | -1.73 | [-4.13, +0.67] | [-8.72, +5.25] | -2.50 | -2.04 | +0.17 | -2.56 |
| 20/40/40 seed 123 − 20/40/40 seed 42 (W2) | 75 | -3.38 | [-5.53, -1.20] | [-5.26, -1.49] | -4.67 | -2.95 | -3.33 | -2.56 |
| 20/40/40 seed 123 − 20/40/40 seed 42 (W2) | 100 | -2.07 | [-4.39, +0.27] | [-12.93, +8.80] | -7.67 | +0.23 | +1.00 | -1.83 |
| 60/40/0 seed 42 − 20/40/40 seed 42 (W2) | 50 | -3.29 | [-5.69, -0.87] | [-6.68, +0.09] | -16.33 | +1.36 | +4.00 | -2.20 |
| 60/40/0 seed 42 − 20/40/40 seed 42 (W2) | 75 | -7.59 | [-9.87, -5.26] | [-15.37, +0.20] | -26.00 | -1.81 | -0.33 | -2.20 |
| 60/40/0 seed 42 − 20/40/40 seed 42 (W2) | 100 | -4.80 | [-7.06, -2.55] | [-6.11, -3.49] | -18.17 | -0.68 | +1.83 | -2.20 |
