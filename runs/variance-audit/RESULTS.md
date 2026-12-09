# W22 — Variance and reproducibility of pretraining comparisons

**Verdict. A +3 percentage-point gain needs replication across pretrained bases.** At the fixed tail-75 endpoint, same-recipe W2 and seed-123 base means differ by **3.38 pp**, two contemporaneous historical-wrapper SFT repeats at seed 1 differ by **1.73 pp**, and rebuilding the W2 base and SFT lineage changes the three-seed mean by **9.33 pp**. Running the committed SFT on both bases reduces the cold gap to **6.88 pp**, including **−29.00 pp Arithmetic**. The W20 tail rerun from the three fixed W2 parents moved the three-seed mean by just **+0.63 pp** at tail 75. The loss logs locate divergence in both pretraining and parent SFT.

## Archive and variance estimates

The CPU inventory validates the exact 638 item IDs, subset assignments and boolean correctness in each file. The combined snapshot contained **889 complete prediction files, 501 unique by file SHA-256 and 388 byte-identical copies**. It covered the visible Kuma `cs433-*` roots and `results` tree, plus 387 checked-in catalog prediction paths. The inventory records correctness-vector digests separately so identical correctness can be inspected even when text or token counts differ. This is a December 8 snapshot of available files. Aggregate-only catalog receipts can establish reported scores but cannot add item-level observations.

Filename-matched, complete groups across the broader archive had an official RMS sample SD of **2.72 pp** over three tail steps (57 trajectories) and **2.96 pp** over three SFT seeds (68 arm/step panels). For Arithmetic those figures were **7.96** and **10.04 pp**. Across all files, changing architectures, recipes and source mixtures also changes the target mean. The table below uses runs with explicitly matched controls to estimate variation near the final d14 recipe.

| Source of variation | Official SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretraining seed, W2 vs seed 123, tail-75 three-seed means | 2.39 | 3.30 | 2.08 | 2.36 | 1.81 |
| Cold rebuild plus SFT execution, cold vs historical W2, tail-75 three-seed means | 6.60 | 24.28 | 3.05 | 0.94 | 0.00 |
| SFT seed within historical W2, tail 75 | 1.02 | 1.53 | 2.39 | 1.80 | 0.63 |
| SFT seed within seed-123 base, tail 75 | 1.64 | 11.17 | 3.40 | 2.57 | 0.63 |
| SFT seed within cold base, tail 75 | 0.91 | 8.55 | 3.12 | 5.84 | 1.27 |
| SFT seed within committed W2, tail 75 | 2.23 | 11.06 | 2.75 | 1.00 | 0.63 |
| Same-seed contemporaneous historical-wrapper SFT repeat, tail 75 | 1.22 | 5.66 | 2.41 | 3.18 | 1.55 |
| W20 fixed-parent tail-75 rerun, RMS paired difference divided by √2 | 0.51 | 0.50 | 0.92 | 1.17 | 0.00 |
| Tail 50/75/100 within the same W2 trajectory, RMS over SFT seeds | 2.13 | 6.87 | 1.99 | 1.55 | 1.47 |
| Tail 50/75/100 within the same seed-123 trajectory, RMS over SFT seeds | 1.21 | 5.96 | 2.85 | 2.76 | 0.63 |
| Tail 50/75/100 within the same cold trajectory, RMS over SFT seeds | 1.35 | 6.13 | 3.25 | 2.08 | 1.27 |

Variance in pp² is the square of each SD. The pretraining-seed and contemporaneous-repeat estimates each have one degree of freedom. SFT-seed spread includes execution noise because each base/seed cell usually has one SFT run. Tail checkpoints come from the same trajectories, and train-seed effects can interact with tail step. The design supports these conditional estimates and leaves a joint additive variance decomposition unidentified. The generated report provides all subsets at all three steps, a distinct mixture contrast and paired item and SFT-seed intervals. The item intervals resample 20,000 times within subset with the same item draws across comparisons and seeds. The seed intervals use paired t intervals over seeds 1, 2 and 42 on the fixed suite.

## Rebuild and replay

- **Pretraining diverged by the second logged update.** W2 and cold both used four L40S ranks, BF16, the same committed underlying base trainer and architecture source, and identical base arguments after resolving the equal mixture. Both printed initial validation BPB `4.155637` and update-0 loss `10.393627`. The update-1 loss was `10.375557` for W2 and `10.375556` for cold. Final loader cursor and source-token counters match exactly. Common held-out token and target hashes match and per-source BPB differences are at most 0.000371. These observations locate a numerical trajectory difference in pretraining before SFT. The exact GPU operation behind it remains unresolved.
- **SFT execution varies on fixed base weights.** The historical W2 seed-1 parent starts at loss `0.502201`, versus `0.502275` on the committed replay. The two contemporary historical-wrapper repeats reached the latter value on their first update and diverged from each other at update 2 on the same node. At tail 75 the committed seed-1 score is 34.84%, between the two historical-wrapper repeats at 33.82% and 35.54%. Over seeds 1, 2 and 42 the committed W2 mean is 37.11%, against the historical 39.55%. A comparison on still newer software or hardware requires a same-checkpoint evaluator control.
- **The SFT code change is concrete.** The historical launcher consumes the seed in its adapter and tags rows to count supervised assistant targets. The committed CLI handles the seed and stop-after cap directly. The corpus and tokenizer hashes, shared task and optimizer modules, all logged LR multipliers and the first 48 actual loader-generated input/target microbatch hashes agree across the contemporary paths. The historical seed-1 metadata reports parent targets `tinygsm=56,535,949`, `metamathqa=20,699,289`, `gsm8k=4,046,860`, `mbpp=467,454` and tail-75 targets `gsm8k=2,560,093`, `tinygsm=1,124,800`, `mbpp=73,130`. The committed metadata omits the counter field. Full-stream input and supervision parity therefore remain unverified.
- **Logged and present runtime evidence agree at the available resolution.** Historical W2 parent and tail, the first committed W2 replay and the contemporary historical repeats logged NVIDIA L40S, driver `560.35.03`, BF16 on SM89 and PyTorch SDPA fallback with FA3 unavailable. Both resident environments currently report Python `3.10.22`, PyTorch `2.9.1+cu128`, CUDA `12.8`, Triton `3.5.1`, kernels `0.17.2`, cuDNN `9.10.2.21` and cuBLAS `12.8.4.1`. The old logs identify SDPA at the wrapper level. They contain no resolved CUDA kernel trace or whole-run stream digests. The available evidence establishes run-to-run nondeterminism and leaves both the exact kernel cause and a systematic historical-wrapper advantage unresolved.
- **A fixed-parent tail rerun reproduces the recipe mean closely.** W20 array `5236388` ran the final tail from the three exact W2 parents and scored 38.18%, 40.18% and 37.59% at updates 50, 75 and 100. The historical means were 38.04%, 39.55% and 38.31%. The paired changes from the item records are +0.14, +0.63 and −0.73 pp. The same-parent result and the first-update logs concentrate the diagnosis on base and parent execution. Both W22 probes start at the first parent update. [W20 control](../sft-tail-interventions/RESULTS.md)

## Arithmetic and the tail

At W2 tail 75, the archived seeds solved 325/476 Arithmetic trials with calls and 6/124 without calls. Cold seed 1 called on **128/200** items, with **260** calls and **52/128** correct among called items. Historical seed 1 called on **163/200**, with **218** calls and **111/163** correct among called items. The committed W2 seed-1 replay had even wider coverage (**170/200**) and still solved only **77/170** with a call. Among the 101 shared-call items in the cold and historical seed-1 contrast, the cold checkpoint lost 32 correct items. Coverage, constructing the right expression and carrying through its return all matter. The earlier failure audit found only 5/59 correct on negative-reference subtraction with a returned call.

The archived predictions usually retain only the solver's normalized math answer. The new W2 step-75 replays matched all **1,914** archived output/token pairs across seeds 1, 2 and 42. Arithmetic used an explicit `####` extraction route on **586/600** trials, including all 331 correct answers. The other 14 used the last-number fallback and were all wrong. **23** wrong answers followed a final calculator return numerically equal to the reference. The rest of the 269 errors lack that final-return signal, so formatting alone cannot account for most errors. Some reference-matching intermediate values can occur by coincidence. The report aggregates exact extraction routes and final-return flags for the new captures without changing scoring or generation.

The validation-selected peak was tail 75 for historical W2 (39.55%), and tail 50 for seed 123 (36.30%) and cold (30.60%). A rule that selects the step from the other two base lineages picks 50 for W2, yielding 38.04%, and picks 75 for the other two. It evaluates transfer across base lineages on the same public items. Within the W20 fixed-parent control, continuing from 75 to 100 shifted the three-seed score by **−2.60 pp**, versus **−1.24 pp** on historical W2. The step effect and the fixed-step rerun effect measure different aspects of tail sensitivity. The generated report includes the step contrast and fixed-parent repeat magnitude by subset.

Averaging the three step **scores** gives each trajectory equal weight at the three fixed steps. The official SFT-seed SD of that mean is about **1.79 pp** on W2, **1.19 pp** on seed 123 and **0.50 pp** on cold. Its seed spread is lower than tail 75 on seed 123 and cold, and higher on historical W2. Averaging the three step **weights** produces one model per SFT seed. The W2 averages scored **38.68%** versus **39.55%** for the rerun step-75 checkpoints (difference **−0.87 pp**, item 95% **[−2.56, +0.76]**, seed 95% **[−8.33, +6.59]**). Official SD rose from **1.02 to 2.09 pp** and Arithmetic SD rose from **1.53 to 5.39 pp**. The seed-123 summary receipts instead show **37.38% versus 36.18%** and official SD **1.39 versus 1.64 pp**. The direction varies by base. Keep the primary endpoint at step 75.

## Protocol for a +3 pp pretraining study

1. Freeze the candidate and W2 control recipe, SFT seed list `1,2,42`, official evaluation and the primary endpoint **tail 75** before looking at candidate scores. Report tails 50 and 100 and the fixed three-step mean as sensitivity results. Give validation-selected recipe or per-seed peaks their own column. Treat an averaged checkpoint as a distinct recipe and choose it prospectively if its matched data warrant it.
2. Pair control and candidate by pretraining initialization seed, corpus build where applicable, rank count, device batch, hardware, environment and actual SFT seed. Compute one candidate-minus-control mean per pretraining seed. Give each base pair equal weight and report the per-pair values, paired pretraining-seed interval across pairs, paired item interval and conditional SFT-seed interval. A fixed-suite train-seed comparison and an item bootstrap answer separate uncertainty questions.
3. A **screen** with one pretraining pair and three SFT seeds can triage candidates. For a **confirmatory** +3 pp comparison, plan **9–14 pretraining-seed pairs with three SFT seeds per base** under the stated variance scenarios. Start with four pairs to calibrate the paired SD, and commit to a final independent comparison or a predeclared sample-size rule. Treat a large cold rebuild gap as a reproducibility issue to resolve before confirming gains.
4. Freeze the source and environment with hashes for trainer, optimizer, model, evaluator, data manifests, tokenizer, base and SFT weights. Record resolved package versions, GPU model and architecture, actual driver, ranks, device batch, dtype, SDPA backend, compile/cache options and CUDA determinism flags. Hash model initialization, input IDs and masked targets for the first updates, and add rolling per-rank hashes and cumulative per-source target counters through each saved step. Record tensor-value hashes and forward/loss receipts around the first divergence. Resume pretraining with the original rank count, loader cursors, schedule and optimizer state. Check the exact ledger against 3e18 FLOPs for each evaluated lineage.
5. Keep the official evaluator at its existing one-answer greedy configuration, with batch size 256. If hardware or code changes, rerun the same frozen step-75 checkpoint and verify per-item equality before comparing newly trained checkpoints. Use a deterministic training setting for paired recipes once the exact-launch probe succeeds and a full-run A/B calibration verifies throughput and score. Pin the selected setting for all subsequent arms.

Power is for +3 pp on this fixed suite, two-sided paired t test, 5% alpha, 80% target power. The planning model takes a **2.4 pp** single-arm base SD (rounded from the noisy 2.39 pp pilot and used conservatively without removing the within-SFT contribution), **1.6 pp** conditional seed/execution SD per arm, and a stated base correlation `rho`. With `S` SFT seeds per base, assumed paired SD is `sqrt(2*(1-rho)*2.4² + 2*1.6²/S)`. The t-statistic's noncentrality is `3*sqrt(n)/paired_SD` at `n-1` degrees of freedom. The mixed-recipe archive does not estimate the candidate/control correlation. Calibrate it from paired base results before narrowing these scenarios.

| Base correlation | SFT seeds/base | Paired SD (pp) | Pair count for 80% | Power at 4 pairs |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1 | 3.30 | 12 | 25% |
| 0.5 | 3 | 2.73 | 9 | 33% |
| 0.5 | 5 | 2.61 | 9 | 36% |
| 0.0 | 1 | 4.08 | 17 | 18% |
| 0.0 | 3 | 3.64 | 14 | 21% |
| 0.0 | 5 | 3.54 | 13 | 22% |

Sensitivity at zero correlation and a 3.4 pp base SD gives 24 pairs with three SFT seeds. The earlier two-base SD is a pilot estimate. No hidden-test score or hidden-test power is inferred from these calculations.

## Provenance, jobs and collection

Scratch root is `/scratch/bche/cs433-variance-audit-ctx_5fa80cb2ff26`. Earlier input and output evidence is in [the source recipe](../sft-final-d14/RESULTS.md), [the d14 seed check](../pretrain-d14-check/RESULTS.md), [the cold rebuild and SFT-repeat audit](../d14-cold-rebuild/RESULTS.md) and [the failure audit](../failure-analysis-d14/RESULTS.md).

| Job | Work | GPU cap | Slurm limit |
| --- | --- | ---: | ---: |
| `5236563` | Average checkpoints at 50/75/100 independently for seeds 1, 2, 42, plus exact step-75 evaluator replays. Tasks 0=W2, 1=seed 123, 2=cold. | 1 across array | 30 min per task |
| `5236564` | Standalone committed trainer probe. Two runs each in default SDPA and strict deterministic math SDPA, eight updates per run. | 1 | 35 min |
| `5236665` | Same controlled probe using the historical one-rank `torchrun` launch, including its NCCL process group. | 1 | 35 min |

Preflight checked the frozen shared source hashes, equality to the committed trainer, syntax, tokenizer and W2 base hashes, and the ancestry and ledgers of all 27 input checkpoints. The weights are averaged in FP32 within each single trajectory and saved in the original dtype. The derived checkpoint inherits tail 100's ledger, **2.999941072080077e18 FLOPs**. The runner records all three source weight hashes. The probe adds approximately `8.962e14` training FLOPs to the archived W2 base per eight-update lineage and uses unchanged optimizer code, schedules and catalog data. No new pretraining was launched. W2 and seed-123 array tasks completed with exit code `0:0`. W2 ran for 5 min 16 s. Cold was pending at the last state check, with a similar expected runtime after dispatch.

### Parent probes

Both parent probes completed. Default SDPA repeats matched **0/105** state tensors at steps 4 and 8 with either launch method. Strict deterministic math SDPA matched **105/105** at both steps in the standalone probe. In the corresponding one-rank `torchrun` probe, both saved model files were **byte-identical** at each step. Standalone short-run throughput after compilation was about **85K vs 100K positions/s**. The deterministic control changed SDPA kernel selection, deterministic policy and cuBLAS workspace together. This identifies a training configuration that fixes early parent repeatability and leaves individual kernel attribution open.

### Pending

The seed-123 paired item and seed intervals, cold weight-average results and extraction analysis for both cohorts are collected by the command below. Exact equality of the model state at updates 4 and 8 qualifies the strict configuration for a future full-run calibration, whose reproducibility and score parity remain unverified.

```bash
ssh kuma 'r=/scratch/bche/cs433-variance-audit-ctx_5fa80cb2ff26; bash "$r/runner/collect.sh" > "$r/report.md" && cat "$r/report.md"'
```

To reproduce from a new study root, generate the local catalog inventory with the command below. Copy the study's Python and shell files into that root's `runner/` and put `local-catalog-inventory.tsv` at the root. Run `bash runner/prepare.sh`, `bash runner/submit.sh average`, `bash runner/submit.sh probe` and `bash runner/probe-torchrun.sh submit` from that root.

```bash
python runs/variance-audit/report.py runs/variance-audit --catalog-only --local-repo . --inventory runs/variance-audit/local-catalog-inventory.tsv
```
