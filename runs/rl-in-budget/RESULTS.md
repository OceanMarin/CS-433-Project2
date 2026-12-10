# W25 code RL under the strict d14 budget

**Tail 25 plus 5M code RL averaged 40.75%, a +1.20 pp difference from the historical 39.55% tail-75 recipe.** The 95% paired item interval was [−0.75, +3.13] pp and the paired seed interval was [−6.95, +9.36] pp. The prespecified primary arm, tail 50 plus 3.2M code RL, averaged **39.37%** (−0.18 pp versus tail 75). The 5M arm leads by point estimate, with uncertainty spanning both a gain and a loss. All 22 saved W25 RL checkpoints passed the strict 3e18 FLOP cap.

## Terminal recipe comparisons

Historical tail 75 is the primary comparator. Results use the official 638-item validation suite, with equal weight for the four subsets and matched SFT seeds 1, 2 and 42.

| Terminal W25 recipe | Official mean | Seed scores (1 / 2 / 42) | Δ vs historical tail 75 | Item 95% CI (pp) | Seed 95% CI (pp) | Δ vs its no-RL start |
|---|---:|---|---:|---|---|---:|
| Tail 50 + 3.2M code RL | 39.37% | 37.47% / 41.42% / 39.23% | −0.18 pp | [−2.11, +1.76] | [−7.56, +7.19] | +1.34 pp |
| Tail 25 + 5M code RL | 40.75% | 37.75% / 40.98% / 43.53% | +1.20 pp | [−0.75, +3.13] | [−6.95, +9.36] | +0.86 pp |

Tail 25 started at 39.89%, already +0.34 pp above historical tail 75. Adding 5M code RL changed the score by +0.86 pp against that exact start, with item and seed intervals of [−0.21, +1.93] pp and [−1.85, +3.58] pp. Python Math rose by 2.33 pp and MBPP Easy fell by 0.73 pp against this start. The 3.2M recipe improved its 38.04% start in all three seed pairs. Its matched-start item interval was [+0.28, +2.38] pp, and the seed interval was [−1.87, +4.54] pp.

Keep historical tail 75 as the reference recipe. If pursuing RL further, prioritize a replication of tail 25 plus 5M code RL with exact matched no-RL starts. Prespecify the terminal readout and the tail-75 contrast so the replication can test the increment from RL and the full allocation separately.

## Validation-selected peaks

The highest checkpoint mean for the 5M schedule was **40.76% at RL update 50** (+1.21 pp versus historical tail 75). The highest individual W25 score was **43.53%**, seed 42 at the terminal checkpoint of that schedule, RL update 100, at **2,999,092,680,473,965,056 FLOPs**. The 3.2M schedule peaked at a three-seed mean of **39.43% at RL update 50**.

## Paired three-seed report

The 95% item interval resamples validation IDs within subsets, using shared IDs across seeds. The paired t interval fixes the validation set and uses two degrees of freedom.

| Endpoint | Control | Official mean | Seed scores (1 / 2 / 42) | Seed differences (pp) | Mean difference (pp) | Item 95% CI (pp) | Seed 95% CI (pp) |
|---|---|---:|---|---|---:|---|---|
| Tail 50, start | Historical tail 75 | 38.04% | 34.77% / 41.28% / 38.05% | -5.52 / +2.90 / -1.93 | -1.52 | [-3.53, +0.45] | [-12.01, +8.98] |
| Tail 50, step-25 | Historical tail 75 | 38.99% | 36.77% / 41.42% / 38.79% | -3.52 / +3.03 / -1.19 | -0.56 | [-2.47, +1.38] | [-8.81, +7.69] |
| Tail 50, step-25 | Matched start | 38.99% | 36.77% / 41.42% / 38.79% | +2.00 / +0.14 / +0.74 | +0.96 | [+0.05, +1.87] | [-1.41, +3.32] |
| Tail 50, step-50 | Historical tail 75 | 39.43% | 37.89% / 41.04% / 39.35% | -2.40 / +2.66 / -0.63 | -0.12 | [-2.05, +1.78] | [-6.50, +6.25] |
| Tail 50, step-50 | Matched start | 39.43% | 37.89% / 41.04% / 39.35% | +3.12 / -0.24 / +1.30 | +1.39 | [+0.34, +2.45] | [-2.79, +5.57] |
| Tail 50, final | Historical tail 75 | 39.37% | 37.47% / 41.42% / 39.23% | -2.82 / +3.03 / -0.75 | -0.18 | [-2.11, +1.76] | [-7.56, +7.19] |
| Tail 50, final | Matched start | 39.37% | 37.47% / 41.42% / 39.23% | +2.70 / +0.14 / +1.17 | +1.34 | [+0.28, +2.38] | [-1.87, +4.54] |
| Tail 25, start | Historical tail 75 | 39.89% | 37.75% / 40.48% / 41.44% | -2.55 / +2.10 / +1.47 | +0.34 | [-1.56, +2.28] | [-5.91, +6.59] |
| Tail 25, step-25 | Historical tail 75 | 40.07% | 37.92% / 40.65% / 41.65% | -2.38 / +2.27 / +1.67 | +0.52 | [-1.39, +2.43] | [-5.76, +6.80] |
| Tail 25, step-25 | Matched start | 40.07% | 37.92% / 40.65% / 41.65% | +0.17 / +0.17 / +0.20 | +0.18 | [-0.76, +1.12] | [+0.13, +0.23] |
| Tail 25, step-50 | Historical tail 75 | 40.76% | 38.64% / 40.78% / 42.86% | -1.65 / +2.39 / +2.89 | +1.21 | [-0.68, +3.07] | [-4.98, +7.39] |
| Tail 25, step-50 | Matched start | 40.76% | 38.64% / 40.78% / 42.86% | +0.89 / +0.30 / +1.42 | +0.87 | [-0.13, +1.90] | [-0.53, +2.27] |
| Tail 25, final | Historical tail 75 | 40.75% | 37.75% / 40.98% / 43.53% | -2.55 / +2.60 / +3.56 | +1.20 | [-0.75, +3.13] | [-6.95, +9.36] |
| Tail 25, final | Matched start | 40.75% | 37.75% / 40.98% / 43.53% | +0.00 / +0.50 / +2.09 | +0.86 | [-0.21, +1.93] | [-1.85, +3.58] |

## Completed runs and measured compute

| Array task | State | Exit code | Elapsed | Node |
|---|---|---|---|---|
| `5237033_0` | COMPLETED | `0:0` | 00:13:21 | kl017 |
| `5237033_1` | COMPLETED | `0:0` | 00:18:52 | kl007 |
| `5237033_2` | COMPLETED | `0:0` | 00:15:10 | kl017 |
| `5237033_3` | COMPLETED | `0:0` | 00:20:36 | kl020 |
| `5237033_4` | COMPLETED | `0:0` | 00:20:50 | kl005 |
| `5237033_5` | COMPLETED | `0:0` | 00:21:17 | kl020 |

Tasks 0–2 used tail 50 and tasks 3–5 used tail 25, each in seed order 1, 2, 42. The collector verified 18 RL evaluations and nine SFT references, including the three newly evaluated tail-25 starts. The full ledger check also covered four saved intermediate RL checkpoints outside the evaluation schedule. The largest ledger was **2,999,212,969,675,843,584 FLOPs**, tail 50 seed 42 at the terminal RL update 64, with **787,030,324,156,416 FLOPs** of headroom.

| Tail start | Terminal RL updates (1 / 2 / 42) | Actual terminal code tokens (1 / 2 / 42) | Terminal lineage FLOPs (1 / 2 / 42) |
|---:|---|---|---|
| 50 | 63 / 64 / 64 | 3,201,358 / 3,213,455 / 3,231,558 | 2,999,150,814,581,142,016 / 2,999,166,495,529,084,416 / 2,999,212,969,675,843,584 |
| 25 | 101 / 100 / 100 | 5,040,675 / 5,007,798 / 5,008,154 | 2,999,151,757,349,070,336 / 2,999,071,200,679,013,888 / 2,999,092,680,473,965,056 |

The [full RL ledger audit](checkpoint-ledgers.tsv) records the measured compute of every saved RL checkpoint.

## W14 evidence and choice of dose

W14 used the same fixed RL pipeline from the W2 tail-75 checkpoints. The W14 report verified checkpoint metadata, official evaluations and per-item predictions. By W25 submission, math-only had completed all three SFT seeds, code-only and 20M+20M mixed had completed seeds 1 and 2, and the 60M+60M mixed arm had no completed evaluation set. Every evaluated W14 RL checkpoint is **SCOUTING ONLY, not submittable**.

| Scope | W14 arm and checkpoint | Seeds | Official mean | Paired mean change from its start |
|---|---|---|---:|---:|
| SCOUTING ONLY, not submittable | Math-only, 20M schedule, about 5.6M actual tokens | 1, 2, 42 | 40.95% | +1.39 pp |
| SCOUTING ONLY, not submittable | Math-only, 20M schedule, about 11.2M actual tokens | 1, 2, 42 | 41.10% | +1.55 pp |
| SCOUTING ONLY, not submittable | Math-only, 20M terminal | 1, 2, 42 | 40.58% | +1.03 pp |
| SCOUTING ONLY, not submittable | Code-only, 20M schedule, about 6.0M actual tokens | 1, 2 | 41.68% | +2.34 pp |
| SCOUTING ONLY, not submittable | Code-only, 20M schedule, about 14.9M actual tokens | 1, 2 | 42.86% | +3.51 pp |
| SCOUTING ONLY, not submittable | Code-only, 20M terminal | 1, 2 | 42.64% | +3.29 pp |
| SCOUTING ONLY, not submittable | Mixed, 20M math + 20M code terminal | 1, 2 | 40.86% | +1.51 pp |

The **SCOUTING ONLY, not submittable** math-only checkpoint at about 11.2M tokens had a 95% paired item interval of [+0.21, +2.87] pp and a paired seed interval of [+0.14, +2.96] pp. At about 5.6M, the item interval was [+0.12, +2.70] pp and the seed interval was [−1.28, +4.07] pp.

We chose code-only because its early gains on both completed seeds were +2.37 and +2.30 pp at about 6M tokens, the closest reported code dose to W25. Arithmetic rose by 8.0 and 5.5 pp and Python Math by 3.0 and 2.5 pp. MBPP Easy fell on both seeds. The fixed code RL stream uses checkable TinyGSM and MBPP problems, and policy gradients train on rollouts generated with the same engine used at evaluation. The W14 code comparison has two seeds and used a later SFT start and a longer RL learning-rate schedule. W25 tests whether the overall gain transfers to the lower doses and earlier SFT starts. [W14 runner and report](../rl-scout/RESULTS.md)

## Compute and lineage

Preflight read the three matching tail checkpoints for every seed and matched the frozen ledgers to `estimate_flops()`. The d14 model costs **1,139,543,640** FLOPs per training position. A pretraining update costs **597,449,055,928,320** FLOPs at 524,288 positions and an SFT update costs **112,021,697,986,560** FLOPs at 98,304 positions. Every submitted arm keeps the original 4,737-update 20/40/40 FineWeb/FineMath/CodeParrot base and the 1,416-update SFT parent on the 2,220-update horizon. The tail checkpoints use the original 150-update horizon, initial LR fraction 0.4 and the original mixture. The planner uses the official 1.35 cost factor, or **1,538,383,914** FLOPs per requested RL token. W14's measured early code cost was about 1.50e9 per actual token.

| Allocation | Pretrain updates | SFT parent | SFT tail | Requested code tokens | Exact pre-RL FLOPs | FLOPs available for RL | Nominal total FLOPs | Nominal margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reuse tail 75 | 4,737 | 1,416 | 75 | 1,600,000 | 2,997,140,529,630,412,800 | 2,859,470,369,587,200 | 2,999,601,943,892,812,800 | 398,056,107,187,200 |
| **Reuse tail 50** | 4,737 | 1,416 | 50 | 3,200,000 | 2,994,339,987,180,748,800 | 5,660,012,819,251,200 | 2,999,262,815,705,548,800 | 737,184,294,451,200 |
| **Reuse tail 25** | 4,737 | 1,416 | 25 | 5,000,000 | 2,991,539,444,731,084,800 | 8,460,555,268,915,200 | 2,999,231,364,301,084,800 | 768,635,698,915,200 |
| Shorten parent and keep tail 75 | 4,737 | 1,150 | 75 | 20,000,000 | 2,967,342,757,965,987,840 | 32,657,242,034,012,160 | 2,998,110,436,245,987,840 | 1,889,563,754,012,160 |
| Shorten pretraining and keep full parent and tail 75 | 4,685 | 1,416 | 75 | 20,000,000 | 2,966,073,178,722,140,160 | 33,926,821,277,859,840 | 2,996,840,857,002,140,160 | 3,159,142,997,859,840 |

The frozen W2 d14 parent archive has update 1,416 for each seed. The older FineWeb d12 double-pass study averaged 24.13%, 24.23%, 25.03% and 25.72% for parent checkpoints 1,314, 1,460, 1,606 and 1,742. Its seed trajectories were mixed, and this is cross-base evidence from a different depth. The cold-rebuild study also showed that retraining SFT introduces substantial variation even at a fixed seed. Trimming the tail reuses exact weights, offers more RL than tail 75, and avoids rerunning either pretraining or the parent. The 5M arm is a secondary allocation that trades another 25 SFT updates for more code rollouts. [SFT schedule](../sft-schedule/RESULTS.md) · [Cold rebuild](../d14-cold-rebuild/RESULTS.md) · [Final recipe](../sft-final-d14/RESULTS.md)

Actual RL accounting sums generation and policy-gradient FLOPs. The token cap is crossed on an update boundary, and realized rollout lengths and padding determine the actual cost. The runner verifies the full inherited ledger and checks the strict cap before each official evaluation. Any saved checkpoint above the cap is labelled **SCOUTING ONLY, not submittable** and excluded from W25 scoring. No tolerance is applied.

## Evaluation and catalog artifacts

The two scheduled intermediate evaluations were RL updates 25 and 50. Each terminal evaluation used the first checkpoint to reach its assigned token count, so terminal steps vary by seed. The paired report uses 20,000 stratified item resamples and paired t intervals across seeds. Tail-50 and tail-75 references use the archived official evaluations. The tail-25 starts were evaluated with the same frozen official evaluator and same suite.

The tokenizer, tail weights and archived official receipts came from `/scratch/bche/cs433-sft-final-d14-9796ab9`. The fixed RL problem build came from W14 job `5234942`. Preflight verified the manifest specs and exclusion signatures and recorded SHA-256 input digests. The fixed course trainer ran with zero math RL tokens.

The [catalog staging directory](catalog/) contains 21 evaluation triplets for the existing W2 d14 base. The `w25-code-rl-t50-3p2m` and `w25-code-rl-t25-5m` recipes use actual RL update numbers in their `-t<step>` suffix. The `w25-no-rl` recipe identifies the newly evaluated tail-25 controls and uses the SFT update in its suffix. All 63 files matched their source SHA-256 digests and passed the catalog indexer's evaluation checks against the existing W2 base UID.

## Reproduction and collection

Scratch root: `/scratch/bche/cs433-rl-in-budget-w25-22ea1327`. For another run, stage the runner in a fresh root, run `bash runner/prepare.sh`, then run `bash runner/submit.sh --test-only` and `bash runner/submit.sh` on Kuma.

For array `5237033`, collect scheduler receipts and rebuild the verified paired report with:

```bash
ssh kuma 'bash /scratch/bche/cs433-rl-in-budget-w25-22ea1327/runner/collect.sh'
```

The command also writes `results/REPORT.snapshot.md` under the scratch root. Preflight accounting is in `preflight.json`, input digests in `inputs.sha256`, and official evaluation receipts and predictions in `results/`.

## W25b larger RL doses and stacked-parent follow-up

### Part 1 design

W25b tests whether reallocating SFT compute to 20M fixed-pipeline RL tokens improves the terminal score over a fresh W25 control. Every task starts from the same frozen W2 d14 base and uses the archived SFT mixtures, optimizer settings, and schedule horizons. The only SFT change in the large-dose arms is the parent stop. Two schedules branch from the **same** fresh shortened parent and tail-25 weights for each seed. The control independently reruns the 1,416-update parent, tail 25, and the W25 5M code-only schedule.

| Arm | SFT parent stop | SFT tail stop | Math RL tokens | Code RL tokens |
|---|---:|---:|---:|---:|
| Large code | 1,190 | 25 | 0 | 20,000,000 |
| Large mixed | 1,190 | 25 | 10,000,000 | 10,000,000 |
| Contemporaneous control | 1,416 | 25 | 0 | 5,000,000 |

The now-complete three-seed W14 code-only 20M result was **42.82%, +3.26 pp** against its starts, with a paired item interval of [+1.74, +4.81] and a paired seed interval of [+3.04, +3.49]. The W14 math-only arm gained +1.55 pp at about 11.2M on a 20M schedule, and the 20M+20M mixed arm gained +1.93 pp at its terminal checkpoint. Those W14 checkpoints are **SCOUTING ONLY, not submittable**. They motivate an equal-budget comparison between code-only and equal math/code allocations from the same shortened start.

The preflight uses the frozen base ledger and the model's 112,021,697,986,560 FLOPs per SFT update. It reserves 1.60e9 FLOPs per requested RL token, allowance for one last update of up to 262,144 tokens per active domain, and another 9e14 FLOPs before taking the largest whole parent cap. This is a planning envelope for cost and overshoot. Actual checkpoint ledgers determine eligibility. The resulting 226-update cut releases **25,316,903,744,962,560 FLOPs** versus the full tail-25 start. Combined with the full start's existing headroom, a shortened start leaves **33,777,459,013,877,760 FLOPs** for RL.

| Arm | Pre-RL FLOPs | Nominal terminal FLOPs at 1.35 × estimate_flops() | Planning envelope |
|---|---:|---:|---:|
| Large code | 2,966,222,540,986,122,240 | 2,996,990,219,266,122,240 | 2,998,641,971,386,122,240 |
| Large mixed | 2,966,222,540,986,122,240 | 2,996,990,219,266,122,240 | 2,999,061,401,786,122,240 |
| Contemporaneous control | 2,991,539,444,731,084,800 | 2,999,231,364,301,084,800 | 2,999,958,875,131,084,800 |

Official evaluation scores the exact no-RL starts and each terminal RL checkpoint plus the saves nearest 25%, 50%, and 75% of the requested total tokens. Only checkpoints with actual measured full lineage FLOPs at or below `3e18` enter the report. The primary endpoint is the terminal score of each large-dose arm versus the contemporaneous terminal 5M control, paired by seed and item. Own-start differences and historical tail-75 differences give additional context. Comparisons of the two short arms hold the starting weights fixed. The comparison against the full-parent control measures the combined compute reallocation.

### Part 1 execution

Kuma array `5238409` passed input and Slurm preflight. Tasks `5238409_0`–`5238409_2` use the shortened parent, and tasks `5238409_3`–`5238409_5` use the full parent, both in seed order 1, 2, 42. Each short-parent task trains both RL branches sequentially on its one L40S. The array allows three concurrent tasks and gives each task a four-hour limit. Scratch root is `/scratch/bche/cs433-rl-in-budget-w25b-a71e30b4`. The collector rendered the pending report after submission. Task `5238409_0` started at 18:01 CET on Dec 8 on `kl002` and had completed over 100 parent SFT updates at the startup check. The other five tasks were pending on priority at that check.

```bash
ssh kuma 'bash /scratch/bche/cs433-rl-in-budget-w25b-a71e30b4/runner/collect.sh'
```

After completion, pass a new scratch catalog directory as the collector's optional argument to stage the verified `w25b-` evaluation triplets before copying them into the repository staging directory.

### Part 2 on the W28b stacked and control parents

**Submitted.** Both arms use the same W2 pretraining weights and the same frozen RL pipeline. The control parent uses 192 positions and a 2,220-update schedule. The stacked parent combines 256 positions with the 1,416-update schedule. Both parents stop at 1,416 updates and share the same tail recipe through update 25. The comparison measures the combined change to parent SFT under RL.

The runner reads the source metadata and verifies the W2 lineage, both SFT stages, data fingerprints, model configuration, and the W28b recipe. Each of the five tail checkpoints available at preflight had an exact lineage total of **2,991,539,444,731,084,800 FLOPs** and **8,460,555,268,915,200 FLOPs** of headroom. This supports the full **5M code-only RL tokens**. The nominal complete lineage is **2,999,231,364,301,084,800 FLOPs**, and the planning envelope including an allowance for the terminal update is **2,999,958,875,131,084,800 FLOPs**. Each job recomputes the dose from its own measured input ledger before training. The strict gate uses actual RL checkpoint ledgers before official evaluation.

| Arm | SFT seed | W28b source task | Kuma RL job | Gate at submission |
|---|---:|---|---|---|
| Control | 1 | `5238352_0` | `5239724` | Verified ready marker |
| Stacked | 1 | `5238352_2` | `5239725` | Verified ready marker |
| Control | 2 | `5238352_3` | `5239726` | Verified ready marker |
| Stacked | 2 | `5238352_5` | `5239727` | Verified ready marker |
| Control | 42 | `5238352_6` | `5239728` | Verified ready marker |
| Stacked | 42 | `5238352_8` | `5239729` | `afterok:5238352_8` and runtime marker check |

All six jobs were pending at **19:20 CET on Dec 8, 2026**. The first five were eligible and waiting on priority. Job `5239729` was waiting on its W28b dependency. Every job checks the source `tail25-ready` marker again before loading its model. Jobs use one L40S each with a 55-minute limit.

Each job evaluates its exact tail-25 start and, as in W25, RL updates **25, 50, and the terminal checkpoint**. The primary comparison is the terminal stacked+RL mean versus terminal control+RL. The report also pairs each RL readout against its own no-RL start and pairs both arms' starts and RL readouts against the historical **39.55%** tail-75 recipe. Item and seed intervals use the same paired protocol as W25.

Scratch root is `/scratch/bche/cs433-rl-in-budget-w25b-stacked-b3686a9d`. The collector renders the paired report and can stage verified evaluation triplets under recipe names beginning `w25b-w28b-`. Results and catalog files are pending.

```bash
ssh kuma 'bash /scratch/bche/cs433-rl-in-budget-w25b-stacked-b3686a9d/runner/collect.sh /scratch/bche/cs433-rl-in-budget-w25b-stacked-b3686a9d/catalog'
```
