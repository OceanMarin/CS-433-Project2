# Cold rebuild gap on the full-budget d14 base

**Verdict — unresolved.** The committed SFT replay on W2 scored 34.84% at tail 75, versus 40.30% historically (−5.45 pp). The three-seed cold-base mean at the same step was 30.23%, compared with 39.55% for W2 and 36.18% for the seed-123 pretraining repeat. The same-base result locates part of the discrepancy within SFT execution. The comparison between the replay and the cold seed-1 score of 31.07% combines a base change with an independent SFT run.

Cold tail 75 trailed W2 by 9.33 pp across the three matched SFT seeds, led by a 34.33 pp Arithmetic difference. Common held-out BPB differed by at most 0.000371. The cold seed-1 tail called the calculator on fewer arithmetic items and emitted more total calls.

## Runs and provenance

W2 is the original d14, 20/40/40 base at update 4,737. Cold is the complete rebuild from commit `d7ad205332302038d7e8affea086408a829e0bb3`, Kuma job `5232394`. The replay and new cold-base runs execute the SFT block extracted from that exact committed `runs/experiment.sh`. The frozen evaluator runs with the published solver, and the existing calculator observer counts tokens after generation. Cold seed 1 reuses its saved tail checkpoints and reproduces the packaged score at update 75.

Every new lineage uses a 1,416-update parent on the 2,220-step schedule and a 100-update tail on the 150-step schedule. The initial LR fractions are 0.8 and 0.4. The shared SFT position count per update is 98,304. All seven data fingerprints matched in the cold rebuild, and both tokenizer files matched W2. The report verifier checks the base ledger and the SFT mixtures, source fingerprints, parent chain and update counts for each result.

| Job | Task | State | Exit | Elapsed | Node |
| --- | --- | --- | --- | --- | --- |
| `5232908` | BPB setup attempt | FAILED | 1:0 | 00:00:06 | kl006 |
| `5232907_0` | W2 replay, SFT seed 1 | COMPLETED | 0:0 | 00:32:09 | kl016 |
| `5232907_1` | Cold seed 1, evaluate saved tails | COMPLETED | 0:0 | 00:02:17 | kl016 |
| `5232907_2` | Cold, SFT seed 2 | COMPLETED | 0:0 | 00:32:29 | kl017 |
| `5232907_3` | Cold, SFT seed 42 | COMPLETED | 0:0 | 00:31:33 | kl016 |
| `5233060` | Common held-out BPB for W2 and cold | COMPLETED | 0:0 | 00:01:47 | kl015 |

Scratch evidence is under `/scratch/bche/cs433-d14-cold-audit-ctx_8effedc19836`. The initial BPB job stopped because the old cold checkout lacks the later study's script path. The retry ran the exact deployed study script from its original runner directory.

## Official validation

All results use the 638-item official suite and equal weight per subset. All recipes have the same checkpoint FLOP ledger at a given tail step.

| Base or reference | SFT seed | Tail step | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 1 | 50 | 31.21% | 24.50% | 36.05% | 61.00% | 3.30% |
| Cold | 2 | 50 | 32.42% | 25.00% | 35.37% | 66.00% | 3.30% |
| Cold | 42 | 50 | 28.17% | 19.50% | 31.97% | 59.00% | 2.20% |
| Cold | Mean | 50 | 30.60% | 23.00% | 34.47% | 62.00% | 2.93% |
| Cold | 1 | 75 | 31.07% | 26.50% | 27.89% | 65.50% | 4.40% |
| Cold | 2 | 75 | 29.26% | 11.00% | 29.93% | 69.50% | 6.59% |
| Cold | 42 | 75 | 30.35% | 25.00% | 34.01% | 58.00% | 4.40% |
| Cold | Mean | 75 | 30.23% | 20.83% | 30.61% | 64.33% | 5.13% |
| Cold | 1 | 100 | 29.80% | 18.50% | 31.29% | 65.00% | 4.40% |
| Cold | 2 | 100 | 30.66% | 17.00% | 36.73% | 64.50% | 4.40% |
| Cold | 42 | 100 | 31.12% | 33.00% | 31.29% | 58.00% | 2.20% |
| Cold | Mean | 100 | 30.53% | 22.83% | 33.11% | 62.50% | 3.66% |
| W2 historical | 1 | 50 | 34.77% | 44.00% | 31.29% | 60.50% | 3.30% |
| W2 historical | 2 | 50 | 41.28% | 60.00% | 36.73% | 64.00% | 4.40% |
| W2 historical | 42 | 50 | 38.05% | 46.50% | 34.01% | 64.00% | 7.69% |
| W2 historical | Mean | 50 | 38.04% | 50.17% | 34.01% | 62.83% | 5.13% |
| W2 historical | 1 | 75 | 40.30% | 56.50% | 34.69% | 64.50% | 5.49% |
| W2 historical | 2 | 75 | 38.39% | 55.50% | 32.65% | 61.00% | 4.40% |
| W2 historical | 42 | 75 | 39.98% | 53.50% | 37.41% | 63.50% | 5.49% |
| W2 historical | Mean | 75 | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% |
| W2 historical | 1 | 100 | 34.75% | 37.50% | 34.01% | 62.00% | 5.49% |
| W2 historical | 2 | 100 | 40.36% | 59.50% | 36.05% | 61.50% | 4.40% |
| W2 historical | 42 | 100 | 39.83% | 59.50% | 34.01% | 62.50% | 3.30% |
| W2 historical | Mean | 100 | 38.31% | 52.17% | 34.69% | 62.00% | 4.40% |
| Seed 123 | 1 | 50 | 35.05% | 47.00% | 34.01% | 57.00% | 2.20% |
| Seed 123 | 2 | 50 | 36.34% | 48.00% | 29.25% | 67.00% | 1.10% |
| Seed 123 | 42 | 50 | 37.51% | 48.00% | 32.65% | 65.00% | 4.40% |
| Seed 123 | Mean | 50 | 36.30% | 47.67% | 31.97% | 63.00% | 2.56% |
| Seed 123 | 1 | 75 | 37.79% | 59.50% | 31.97% | 57.50% | 2.20% |
| Seed 123 | 2 | 75 | 34.52% | 38.00% | 35.37% | 62.50% | 2.20% |
| Seed 123 | 42 | 75 | 36.22% | 54.00% | 28.57% | 59.00% | 3.30% |
| Seed 123 | Mean | 75 | 36.18% | 50.50% | 31.97% | 59.67% | 2.56% |
| Seed 123 | 1 | 100 | 36.99% | 50.50% | 35.37% | 61.00% | 1.10% |
| Seed 123 | 2 | 100 | 33.86% | 33.50% | 36.73% | 63.00% | 2.20% |
| Seed 123 | 42 | 100 | 37.89% | 49.50% | 32.65% | 65.00% | 4.40% |
| Seed 123 | Mean | 100 | 36.25% | 44.50% | 34.92% | 63.00% | 2.56% |
| W2 replay | 1 | 50 | 32.13% | 37.50% | 30.61% | 56.00% | 4.40% |
| W2 replay | 1 | 75 | 34.84% | 39.50% | 31.97% | 63.50% | 4.40% |
| W2 replay | 1 | 100 | 34.97% | 43.00% | 34.69% | 60.00% | 2.20% |

| Tail step | Pretraining FLOPs | Parent SFT FLOPs | Tail SFT FLOPs | Total FLOPs |
|---:|---:|---:|---:|---:|
| 50 | 2.830116177932452e+18 | 1.586227243489690e+17 | 5.601084899328000e+15 | 2.994339987180749e+18 |
| 75 | 2.830116177932452e+18 | 1.586227243489690e+17 | 8.401627348992000e+15 | 2.997140529630413e+18 |
| 100 | 2.830116177932452e+18 | 1.586227243489690e+17 | 1.120216979865600e+16 | 2.999941072080077e+18 |

## Paired changes across SFT seeds

As in the d14 check, the 95% item intervals use 20,000 paired, stratified bootstrap draws with the same sampled validation item IDs across checkpoints and SFT seeds. The 95% seed intervals are paired t intervals over seeds 1, 2 and 42. Those intervals condition on the particular base checkpoints.

| Contrast | Tail | Official Δ (pp) | Item 95% CI | SFT seed 95% CI | Seed deltas 1, 2, 42 | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold − W2 historical | 50 | -7.44 | [-9.55, -5.31] | [-15.87, +1.00] | -3.56, -8.86, -9.88 | -27.17 | +0.45 | -0.83 | -2.20 |
| Cold − W2 historical | 75 | -9.33 | [-11.46, -7.21] | [-9.98, -8.68] | -9.23, -9.13, -9.63 | -34.33 | -4.31 | +1.33 | +0.00 |
| Cold − W2 historical | 100 | -7.79 | [-10.05, -5.50] | [-14.01, -1.57] | -4.95, -9.70, -8.70 | -29.33 | -1.59 | +0.50 | -0.73 |
| Cold − seed 123 | 50 | -5.70 | [-7.98, -3.42] | [-13.54, +2.14] | -3.84, -3.92, -9.34 | -24.67 | +2.49 | -1.00 | +0.37 |
| Cold − seed 123 | 75 | -5.95 | [-8.11, -3.79] | [-7.77, -4.13] | -6.72, -5.26, -5.86 | -29.67 | -1.36 | +4.67 | +2.56 |
| Cold − seed 123 | 100 | -5.72 | [-7.88, -3.51] | [-11.17, -0.27] | -7.20, -3.20, -6.76 | -21.67 | -1.81 | -0.50 | +1.10 |

## Common held-out bits per byte

The original d14 check runner scores 10,485,760 positions per source with four ranks. The two new receipts and archived W2 receipt agree on each ordered input/target token digest and per-batch byte count.

| Source | W2 BPB | Cold BPB | Cold − W2 |
| --- | ---: | ---: | ---: |
| FineWeb | 1.029535 | 1.029601 | +0.000066 |
| FineMath | 0.681865 | 0.681494 | -0.000370 |
| CodeParrot | 0.443802 | 0.443947 | +0.000145 |

## Arithmetic calculator use

The observer counts complete calculator request spans, and verifies returned calculator output spans separately. Correct counts in call strata are descriptive because the model chooses when and how to call the calculator.

| Base | SFT seed | Tail | Items with calls / 200 | Total calls | Items with returns / 200 | Total returns | Correct with calls | Correct without calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 1 | 50 | 147 | 270 | 147 | 268 | 47 | 2 |
| Cold | 1 | 75 | 128 | 260 | 128 | 257 | 52 | 1 |
| Cold | 1 | 100 | 153 | 311 | 153 | 311 | 37 | 0 |
| Cold | 2 | 50 | 104 | 199 | 104 | 199 | 44 | 6 |
| Cold | 2 | 75 | 81 | 155 | 81 | 155 | 17 | 5 |
| Cold | 2 | 100 | 112 | 246 | 112 | 246 | 31 | 3 |
| Cold | 42 | 50 | 172 | 416 | 172 | 416 | 38 | 1 |
| Cold | 42 | 75 | 136 | 258 | 135 | 256 | 46 | 4 |
| Cold | 42 | 100 | 155 | 286 | 155 | 286 | 66 | 0 |
| W2 historical | 1 | 50 | 140 | 178 | 140 | 178 | 86 | 2 |
| W2 historical | 1 | 75 | 163 | 218 | 163 | 218 | 111 | 2 |
| W2 historical | 1 | 100 | 144 | 229 | 144 | 228 | 72 | 3 |
| W2 historical | 2 | 50 | 158 | 180 | 158 | 180 | 118 | 2 |
| W2 historical | 2 | 75 | 151 | 182 | 151 | 182 | 108 | 3 |
| W2 historical | 2 | 100 | 175 | 215 | 175 | 215 | 117 | 2 |
| W2 historical | 42 | 50 | 162 | 217 | 162 | 217 | 88 | 5 |
| W2 historical | 42 | 75 | 162 | 199 | 162 | 199 | 106 | 1 |
| W2 historical | 42 | 100 | 174 | 222 | 174 | 222 | 117 | 2 |
| W2 replay | 1 | 50 | 163 | 241 | 162 | 239 | 71 | 4 |
| W2 replay | 1 | 75 | 170 | 269 | 170 | 266 | 77 | 2 |
| W2 replay | 1 | 100 | 170 | 245 | 169 | 241 | 86 | 0 |

Seed-1 tail-75 item pairing compares the 200 Arithmetic items by each checkpoint's call usage.

| Calculator-use stratum | Items | Cold correct | Historical correct | Cold − historical correct |
| --- | ---: | ---: | ---: | ---: |
| Both | 101 | 45 | 77 | -32 |
| Historical only | 62 | 1 | 34 | -33 |
| Cold only | 27 | 7 | 2 | 5 |
| Neither | 10 | 0 | 0 | 0 |

The cold model attempted 260 calls on 128 items, compared with 218 calls on 163 items for historical seed 1. Of the 60 fewer correct answers, 32 came from the 101 items on which both checkpoints called the calculator and 33 came from historical-only-call items. The cold-only-call stratum offset five. The same-base replay used the calculator on 170 items with 269 total calls and scored 39.50% Arithmetic, versus 56.50% historically. These measurements capture coverage and repeated calls. They leave the cause of lower correctness on shared calculator items unresolved.

## SFT replay checks

The original parent is Kuma task `5230319_0`. Its tail was evaluated in W4d task `5231358_6`, the seed-1 member of tasks 6–8. The same-base replay uses the original W2 checkpoint and exact W2 corpus. Each GSM8K, MBPP, TinyGSM and MetaMathQA train and held-out JSONL file in the cold corpus was also checked against W2 byte for byte. Both tokenizer files matched. Historical and current `tasks/registry.py`, `tasks/common.py`, `tasks/customjson.py`, `nanochat/common.py`, `nanochat/tokenizer.py` and `nanochat/optim.py` matched byte for byte. Both environments currently report Python 3.10.22, PyTorch 2.9.1+cu128 and CUDA 12.8. The calculator observer source matched the one deployed in W4d.

The only `chat_sft.py` argument metadata differences for both stages are the explicit `seed=1` and the inactive `fixed_steps=false` in the committed trainer. The historical wrapper consumes the seed before entering the trainer. Both paths use `random.Random(1)` to shuffle the complete assembled training mixture and keep validation order unchanged. The one-pass best-fit packing branch is shared, with the committed `--stop-after` implementing the historical adapter's completed-update cap. The historical wrapper tags source rows to count supervised targets. That tag is used for diagnostics in its loader. The archived logs agree on all 1,416 parent and 100 tail logged learning-rate multipliers at their displayed precision.

The first same-base replay parent update logged loss **0.502275**, compared with **0.502201** historically. The first tail update logged **0.034406** versus **0.029511**. The divergence therefore appears in the parent SFT log before tail training or evaluation. Historical logs provide no first-microbatch input or target digests to compare, so these observations leave the reason for the first-loss difference open. The scratch `loader-audit.json` records the comparisons.

## Historical-wrapper repeats versus the committed SFT block

**Verdict — run-to-run SFT nondeterminism.** Two independent repetitions of the historical path on W2 with seed 1 differed by **5.06 pp** at tail 50 (sample SD **3.58 pp**) and **1.73 pp** at tail 75 (SD **1.22 pp**). The committed seed-1 score of **34.84%** at tail 75 sits between the historical-wrapper repeats of **33.82%** and **35.54%**. Both repeats also fell below the archived **40.30%** with the historical wrapper.

The contemporaneous seed-2 replay scored **41.04%** with the historical path and **39.31%** with the committed path at tail 75. The committed seed-42 run scored **37.17%** at tail 75 and **41.89%** at tail 50. The two historical seed-1 loss logs agree at parent update 1 and diverge at update 2. The first 48 input and target microbatch hashes match across paths for each seed in a separate loader audit. The experiment demonstrates same-path variability and leaves the contributing GPU operation and any systematic path effect unresolved. The matched seed-2 launches also ran on different nodes.

All five jobs reused the exact W2 d14 checkpoint and SFT corpus. The historical path ran the parent-only prefix of the unchanged base-selection runner, then the original final-d14 runner with the new parent linked into a separate output tree. The committed path ran the production SFT block from `d7ad205332302038d7e8affea086408a829e0bb3`. Both paths used one L40S per run, fresh optimizers, 1,416 parent updates, and 100 tail updates at initial LR fraction 0.4. The shared horizons were 2,220 and 150. Verified lineage FLOPs at tail 100 were `2.999941072080077e18`. The official evaluator scored each saved tail on all 638 items.

All five Slurm allocations started at the same second. Evidence remains under `/scratch/bche/cs433-d14-sft-repeats-ctx_1d01d0e2772c`.

| Path | SFT seed | Slurm | Node | Wall-clock | Exit code |
| --- | --- | --- | --- | --- | --- |
| A-s1-a | 1 | `5233194` | kl015 | 00:34:06 | 0:0 |
| A-s1-b | 1 | `5233195` | kl015 | 00:34:45 | 0:0 |
| A-s2 | 2 | `5233196` | kl015 | 00:34:18 | 0:0 |
| B-s2 | 2 | `5233197` | kl016 | 00:32:15 | 0:0 |
| B-s42 | 42 | `5233198` | kl016 | 00:31:58 | 0:0 |

### Official validation

A is the historical wrapper. B is the committed SFT block. B seed 1 comes from task `5232907_0` in the preceding study. Archived A is the original W4d result for that seed.

| Run | Tail updates | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
| --- | --- | --- | --- | --- | --- | --- |
| A-s1-a | 50 | 32.01% | 37.00% | 26.53% | 59.00% | 5.49% |
| A-s1-a | 75 | 33.82% | 38.00% | 35.37% | 57.50% | 4.40% |
| A-s1-a | 100 | 34.32% | 39.00% | 31.97% | 63.00% | 3.30% |
| A-s1-b | 50 | 37.07% | 52.50% | 31.97% | 60.50% | 3.30% |
| A-s1-b | 75 | 35.54% | 46.00% | 31.97% | 62.00% | 2.20% |
| A-s1-b | 100 | 33.80% | 43.00% | 27.89% | 61.00% | 3.30% |
| A-s2 | 50 | 41.44% | 66.00% | 31.97% | 64.50% | 3.30% |
| A-s2 | 75 | 41.04% | 62.50% | 31.97% | 67.50% | 2.20% |
| A-s2 | 100 | 38.97% | 58.00% | 31.29% | 65.50% | 1.10% |
| B-s2 | 50 | 39.73% | 66.00% | 27.21% | 63.50% | 2.20% |
| B-s2 | 75 | 39.31% | 61.50% | 29.93% | 62.50% | 3.30% |
| B-s2 | 100 | 38.51% | 60.00% | 29.25% | 61.50% | 3.30% |
| B-s42 | 50 | 41.89% | 60.50% | 38.78% | 65.00% | 3.30% |
| B-s42 | 75 | 37.17% | 48.50% | 35.37% | 61.50% | 3.30% |
| B-s42 | 100 | 38.43% | 48.00% | 33.33% | 68.00% | 4.40% |
| B-s1 | 50 | 32.13% | 37.50% | 30.61% | 56.00% | 4.40% |
| B-s1 | 75 | 34.84% | 39.50% | 31.97% | 63.50% | 4.40% |
| B-s1 | 100 | 34.97% | 43.00% | 34.69% | 60.00% | 2.20% |
| Archived A-s1 | 50 | 34.77% | 44.00% | 31.29% | 60.50% | 3.30% |
| Archived A-s1 | 75 | 40.30% | 56.50% | 34.69% | 64.50% | 5.49% |
| Archived A-s1 | 100 | 34.75% | 37.50% | 34.01% | 62.00% | 5.49% |
| Archived A-s2 | 50 | 41.28% | 60.00% | 36.73% | 64.00% | 4.40% |
| Archived A-s2 | 75 | 38.39% | 55.50% | 32.65% | 61.00% | 4.40% |
| Archived A-s2 | 100 | 40.36% | 59.50% | 36.05% | 61.50% | 4.40% |
| Archived A-s42 | 50 | 38.05% | 46.50% | 34.01% | 64.00% | 7.69% |
| Archived A-s42 | 75 | 39.98% | 53.50% | 37.41% | 63.50% | 5.49% |
| Archived A-s42 | 100 | 39.83% | 59.50% | 34.01% | 62.50% | 3.30% |

### Same-seed repeats and matched path differences

The controlled run-to-run SD is the sample standard deviation across the two new A runs at seed 1. The archived seed-1 result is shown as a separate reference.

| Tail updates | A seed-1 repeat mean | Run-to-run SD (pp) | Absolute spread (pp) | Archived A seed 1 |
| --- | --- | --- | --- | --- |
| 50 | 34.54% | 3.58 | 5.06 | 34.77% |
| 75 | 34.68% | 1.22 | 1.73 | 40.30% |
| 100 | 34.06% | 0.37 | 0.52 | 34.75% |

| Official-score contrast (pp) | Tail 50 | Tail 75 | Tail 100 |
| --- | --- | --- | --- |
| B seed2 - A seed2 | -1.72 | -1.74 | -0.46 |
| B seed42 - archived A seed42 | +3.84 | -2.81 | -1.40 |
| B seed1 - A seed1 repeat mean | -2.41 | +0.16 | +0.92 |

### First parent updates

Loss values are the training log's debiased exponential moving average at the first three completed updates.

| Run | Update 1 | Update 2 | Update 3 | Saved parent SHA-256 prefix |
| --- | --- | --- | --- | --- |
| A-s1-a | 0.502275 | 0.582019 | 0.609839 | `383e4f02515b` |
| A-s1-b | 0.502275 | 0.582102 | 0.609959 | `67ab8b45a72f` |
| A-s2 | 0.534039 | 0.518246 | 0.486085 | `3e097ae9c36f` |
| B-s2 | 0.534039 | 0.518264 | 0.486119 | `4575cd0e9666` |
| B-s42 | 0.524303 | 0.584699 | 0.551369 | `d7e10b799a29` |
| B-s1 | 0.502275 | 0.582124 | 0.609895 |  |
| Archived A-s1 | 0.502201 | 0.581972 | 0.609963 |  |

The input audit executed each path's actual seeded mixture and packing generator on CPU, outside training, with the same rank and batch size. It hashed the integer input and masked target tensors for the first microbatch and the concatenation of the first 48 microbatches, which supply three optimizer updates.

| Seed | First input SHA-256 prefix | First target SHA-256 prefix | Both path digests match at 1 and 48 microbatches |
| --- | --- | --- | --- |
| 1 | `7ccc808fda05eb20` | `e2c9f5644c6e03da` | Yes |
| 2 | `9b4eac67fc678236` | `2f64ebe20a0a9542` | Yes |
| 42 | `4754adc2eb57c1a7` | `e1746fb4b20b43cc` | Yes |
