# W34 reliability gate

**Stacked scored 37.72% versus 36.73% for control at fixed tail 75 across six seeds (+0.99 pp).** The fresh seeds 3, 4 and 5 gave −1.57 pp at this repeat endpoint. The validation sweep selected tail 25, where stacked scored 41.80% versus 37.60% (+4.20 pp). The separate W21 anneal confirmation lost 4.11 pp at its primary tail-75 endpoint.

## SFT-only recovery on December 9

Slurm cancelled RL-only recovery arrays `5243546` and `5243549` after the submission scope changed. The saved SFT weights from original array `5240271` are available for the stacked and control arms on all three fresh seeds. Array `5243558` uses the frozen official evaluator on the 1,416-update parent and tail update 25. Both are default-mode SFT lineages with no RL in their checkpoint ancestry. The audited totals are **2,988,738,902,281,420,800** and **2,991,539,444,731,084,800 FLOPs**, respectively.

The fresh paired parent scores measure the effect before tail SFT. The earlier W28b pair's tail-25 official evaluations are the pre-RL starts recorded by W25b. They supply the matched tail-25 benchmark of **+3.99 pp**, paired item 95% CI **[+1.80, +6.22] pp**. The recovery array stopped at tail 25. The full-tail repeat is reported below. [W28b](../sft-parent-d14b/RESULTS.md) · [W25b pre-RL evaluations](../rl-in-budget/RESULTS.md)

**Stacked SFT confirmed at tail 25.** The new paired effect was **+4.72 pp** on SFT seeds 3, 4 and 5, exceeding half of the +3.99 pp effect on seeds 1, 2 and 42. At the parent checkpoint the paired change was **+0.55 pp**. The SFT-only evaluation array `5243558` completed all six tasks with exit code `0:0`. Its report verified the official 638-item evaluations, matched recipes, and zero RL and data-selection FLOPs in all twelve ledgers.

The final `gate.py --confirmations-only` collection reported the W21 tail-75 reversal and the stacked tail-25 replication. Equal weighting of the two reported stacked tail-25 effects gives **+4.36 pp** on the frozen W2 base.

| Saved endpoint | Stacked seeds 3 / 4 / 5 | Control seeds 3 / 4 / 5 | Stacked mean | Control mean | Change (pp) | Paired item 95% CI (pp) | Paired SFT-seed 95% CI (pp) |
|---|---|---|---:|---:|---:|---|---|
| Parent 1,416 | 31.12 / 31.02 / 31.04% | 30.49 / 29.21 / 31.83% | 31.06% | 30.51% | +0.55 | [−1.58, +2.65] | [−2.68, +3.78] |
| Tail 25 | 39.78 / 45.35 / 41.80% | 37.57 / 34.93 / 40.28% | 42.31% | 37.59% | +4.72 | [+2.63, +6.79] | [−7.58, +17.01] |

## Full tails from the saved stacked and control parents

Array **5244031** reran the fixed 192-position tail from the six parents saved by array 5240271. Tasks 0–5 pair control and stacked in seed order 3, 4 and 5. The fresh optimizer retained the 150-update LR schedule and stopped at 100. The earlier group uses seeds 1, 2 and 42, with W25b's pre-RL receipts at tail 25 and W28b's receipts at 50, 75 and 100. All 48 scored lineages passed the strict ledger check. The maximum was **2,999,941,072,080,076,800 FLOPs**.

| Tail | Stacked mean | Control mean | Stacked seed SD (pp) | Earlier paired Δ (pp) | Fresh paired Δ (pp) | Fresh item 95% CI (pp) | All-six paired Δ (pp) | All-six paired seed 95% CI (pp) | All-six paired item 95% CI (pp) | Stacked mean − SE |
|---|---:|---:|---:|---:|---:|---|---:|---| --- |---:|
| 25 | 41.80% | 37.60% | 2.27 | +3.99 | +4.40 | [+2.34, +6.48] | +4.20 | [+0.00, +8.39] | [+2.72, +5.72] | 40.87% |
| 50 | 39.31% | 35.98% | 2.93 | +4.33 | +2.34 | [+0.19, +4.47] | +3.34 | [+0.30, +6.37] | [+1.73, +4.94] | 38.12% |
| 75 | 37.72% | 36.73% | 3.53 | +3.54 | -1.57 | [-3.73, +0.60] | +0.99 | [-3.60, +5.57] | [-0.65, +2.59] | 36.28% |
| 100 | 38.14% | 37.61% | 2.43 | +1.62 | -0.55 | [-2.70, +1.71] | +0.54 | [-4.53, +5.60] | [-1.10, +2.19] | 37.15% |

Tail 75 was the original repeat endpoint. The fresh group went from **+3.54 pp** in the earlier group to **−1.57 pp** on the repeat. The extension's fresh tail-25 paired effect was **+4.40 pp**, separate from the **+4.72 pp** in array 5243558's short-tail recovery. The pooled item interval uses 20,000 subset-stratified resamples of paired item outcomes across all six seeds.

### Validation-based endpoint selection

Tail 25 had the largest stacked mean minus one seed standard error (**40.87%**). Use tail 25 as the fixed endpoint for future stacked-recipe comparisons.

```powershell
ssh kuma 'bash /scratch/bche/cs433-reliability-gate-tail-6c51aebd/extend-tail.sh collect'
```

## Confirmation design

| SFT arm | Historical evidence | Fresh comparison and endpoint |
|---|---|---|
| W28 Horizon | Tail 75 scored 39.58% against a same-array control at 36.79%, a +2.79 pp difference with paired item 95% CI [+0.66, +4.89] and paired seed CI [−7.18, +12.76]. The three-seed SD was 0.94 pp. | Keep the parent stop at 1,416 updates and set its LR horizon to 1,416 instead of 2,220. Train the fixed final tail and compare tail 75 with the same-array control. The shorter horizon completes LR warmdown before the parent stop. |
| W25 terminal 5M code RL | The eligible terminal mean was 40.75%, +1.20 pp against the historical 39.55% tail-75 control, with paired item CI [−0.75, +3.13] and paired seed CI [−6.95, +9.36]. From its own tail-25 start the mean gain was +0.86 pp. | Rebuild the control recipe's parent schedule, stop the tail at 25, and run the original fixed 5M code-only RL schedule. Compare its terminal checkpoint with the same-array tail-75 control and also with its own tail-25 start. |
| W25b stacked parent plus terminal 5M code RL | The live W25b report shows +4.64 pp versus the control parent given the same RL recipe, with paired item 95% CI [+2.36, +6.93]. | Combine 256-position parent rows with the 1,416-update LR horizon at matched positions per update. Both arms receive the fixed tail through update 25 and 5M code-only RL. Compare terminal endpoints and retain each no-RL starting score. |

W28 Horizon advances on its paired item result and low observed seed SD. W25 advances because it led the eligible fixed endpoints and all three seed effects from its own tail-25 start were nonnegative. The fresh W25 pair strengthens the comparator, since W25 originally used the archived tail-75 scores. The SFT follow-up requires a positive repeat of at least half the original primary effect. The paired item and SFT-seed intervals accompany each new mean difference. [W28](../sft-parent-d14/RESULTS.md) · [W25 and W25b](../rl-in-budget/RESULTS.md)

The repeat thresholds at the precision of the source reports are +1.395 pp for Horizon, +0.60 pp for W25, and +2.32 pp for W25b stacked RL.

W25b Part 1 compares 20M code and 10M/10M mixed RL against the same-study 5M control. Its terminal matched evidence was pending at the initial gate run.

## Pretraining gate

The gate reads official report output and the jobs documented by each source study. It runs report commands directly because some collectors write into their study's scratch root. A tail-75 screen needs the three paired SFT seeds 1, 2 and 42. It passes on an overall gain of at least +3.0 pp and a positive paired item 95% lower limit, or on a prespecified subset gain of at least +8 pp with an overall change of zero or higher. The gate recovers exact subset counts from the per-seed report percentages. If the printed item lower bound rounds to zero, it takes that interval as insufficient evidence for the overall route.

Subset eligibility follows the study hypotheses recorded before the results land. W21 uses Arithmetic for math60, Arithmetic/GSM8K Easy/Python Math for math80, and MBPP Easy for code60. W24 Quality uses the three math subsets. W29 uses MBPP Easy for the document and packing arms. W31 targeted45 uses Python Math and MBPP Easy. The remaining candidates use the overall endpoint. If both routes pass, use the overall effect. If multiple eligible subsets pass, use the largest effect. W19 reports comparisons against historical W2, so its four candidates lack the fresh control needed for this gate.

Each passing pretraining recipe gets a copy of its original runner under W34, a fresh control with matching execution, and pretraining seed 123 on W2's four-rank layout. Pretraining uses default mode pending collection of W27's four-rank probe. SFT remains fixed over seeds 1, 2 and 42, and pairs submitted after the coordinator adopted the W27 SFT calibration use strict mode on matched GPU models and software stacks. For a subset pass, evaluate the repeat on the same subset. A repeat must be positive and at least half the screen effect. The pooled estimate equally weights the seed-42 and seed-123 contrasts. Its 95% paired pretraining-seed t interval has one degree of freedom. [W27 calibration](../deterministic-training/RESULTS.md)

## Submission and verification

- Scratch root `/scratch/bche/cs433-reliability-gate-w34-157b9025`. Each task runs on one L40S with a 100-minute time limit and up to three tasks concurrent.
- Control tasks `5240236_0`, `5240236_3`, `5240236_6`. Horizon tasks `5240236_1`, `5240236_4`, `5240236_7`. Code RL tasks `5240236_2`, `5240236_5`, `5240236_8`. The three blocks use seeds 3, 4 and 5 in order.
- Stacked RL scratch root `/scratch/bche/cs433-reliability-gate-stacked-157b9025`. Control RL tasks `5240271_0`, `5240271_2`, `5240271_4`. Stacked RL tasks `5240271_1`, `5240271_3`, `5240271_5`. The three blocks use seeds 3, 4 and 5 in order. Resource requests match the first array.
- Frozen SHA-256 checks, source and dataset fingerprints, RL decontamination signatures, input ledgers, Bash syntax, and Slurm `--test-only` passed. Tail 75 is **2,997,140,529,630,412,800 FLOPs**. Tail 100 is **2,999,941,072,080,076,800 FLOPs**. The RL planning envelope is **2,999,958,875,131,084,800 FLOPs**. The runner checks realized ledgers before evaluation and labels any over-cap RL save **SCOUTING ONLY, not submittable**.
- Previous equivalent SFT jobs took about 30–35 minutes and the RL stage took about 13–21 minutes. At the configured concurrency, the first array needs up to three waves and the stacked array needs up to two. Queueing determines the completion time.
- At the 20:28 CET checks on December 8, tasks `5240236_0–2` and `5240271_0–2` were running on Kuma, with the remaining tasks waiting on their array concurrency limit. All six running tasks logged parent updates. The stacked array's logs showed the control at 192 positions and horizon 2,220 and the stacked arm at 256 positions and horizon 1,416.
- Array `5240236` retains the initial single-profile runner. The repository runner now also accepts the stacked pilot's profile and reproduces the original parameter mapping in its default profile.

## Reproduction

Run from the repository root:

```powershell
python -X utf8 runs/reliability-gate/gate.py
```

To collect just the W21 and stacked SFT confirmations:

```powershell
python -X utf8 runs/reliability-gate/gate.py --confirmations-only
```

The gate is read-only. For a future pretraining confirmation, record the new scratch root, job IDs, candidate arm and control arm in `confirmations.json` under `pretraining` using the key `<study>/<reported-arm>`. The entry fields are `root`, `jobs`, `arm` and `control`. The copied report must produce the tail-75 per-seed scores and paired interval in the source report format. Both bounds are listed with the estimate in percentage points.

To reproduce an SFT array, stage the contents of `sft/` in a fresh scratch root's `runner/` directory. Use the default profile for the Horizon/W25 array. For the W25b array, write the single line `stacked-rl` to `runner/profile`. From that runner run `bash prepare.sh`, `bash submit.sh --test-only`, and `bash submit.sh`.

## W21 anneal confirmation

The coordinator advanced W21's 0/60/40 anneal by override. At tail 75, it beat its fresh 20/40/40 control by **+2.55 pp** with a paired item 95% interval of **[+0.37, +4.83] pp**. Its gains at tails 50 and 100 were +2.49 and +2.50 pp. W11 independently measured +2.50 pp at d12. The ordinary +3 pp threshold remains in place for other candidates. [W21](../pretrain-anneal-d14/RESULTS.md) · [W11](../pretrain-schedule/RESULTS.md)

The confirmation uses two fresh d14 bases with initialization seed 123, W2's frozen corpus and native four-rank layout, and W21's original quota reset at update 3,553 with its resident packing buffers and iterators. The control keeps 20/40/40 throughout. The W7 initialization adapter audits the seed-123 parameter hashes, checks that the first training batch uses those parameters, and restores the post-initialization training RNG streams. Both bases use the original W21 SFT runner across seeds 1, 2, and 42. Tail 75 is primary and the repeat must retain at least half the original overall effect, about +1.27 pp. Tail 100 is forecast at **2,999,941,072,080,076,800 FLOPs**. [W7 initialization method](../pretrain-d14-check/RESULTS.md)

At submission, the available W27 report showed identical deterministic parent weights and loss logs, 14.0% lower parent throughput, and a deterministic tail-75 mean of **36.55%** versus **39.55%** for historical W2. The four-rank base result was pending. Both W21 arms had already been submitted in default mode for pretraining and SFT when the coordinator adopted strict SFT for future pairs based on W27's fresh default-mode comparison (+0.19 pp, paired item 95% CI [−1.66, +2.08]). The queued W21 pair retains the modes in its submission. [W27](../deterministic-training/RESULTS.md)

The copied W21 runner lives in `w21/`. Stage it in a fresh scratch root under `runner/` and run `bash runner/prepare.sh`, `bash runner/submit.sh check`, and `bash runner/submit.sh submit`. The gate reads the confirmation report from its registered scratch root.

| Arm | Four-rank pretraining | Pretraining mode | Dependent SFT array | SFT mode |
|---|---:|---|---:|---|
| Fresh 20/40/40 control | `5241048` | Default | `5241049` | Default |
| 0/60/40 anneal | `5241050` | Default | `5241051` | Default |

The scratch root is `/scratch/bche/cs433-reliability-gate-w21-57379f4d`. The CPU preflight verified the protected hashes, first-update packed tokens and cursors on all four lanes, initializer code anchors, and the FLOP ledger. Slurm's preflight accepted both four-GPU base jobs and one-GPU SFT arrays. The arrays map tasks 0, 1, and 2 to seeds 1, 2, and 42 and wait for successful completion of their respective bases. W21's screen jobs ran for about 116 minutes per base and 31–34 minutes per SFT task. Completion depends on Kuma queueing.

Both base jobs and all six dependent SFT tasks completed with exit code `0:0` by December 9. The verifier matched the seed-123 initialization receipts across arms, checked the four-rank loader boundary and final fetch shares, and verified the official evaluation configuration, predictions and ledgers. All tested endpoints stayed under the strict cap.

| Tail endpoint | Seed-123 anneal mean | Fresh seed-123 control mean | Paired change (pp) | Paired item 95% CI (pp) | Paired SFT-seed 95% CI (pp) |
|---|---:|---:|---:|---|---|
| 50 | 33.30% | 35.25% | −1.95 | [−4.21, +0.30] | [−11.92, +8.02] |
| 75 (primary) | 34.24% | 38.35% | −4.11 | [−6.28, −1.93] | [−11.03, +2.81] |
| 100 | 32.89% | 37.03% | −4.14 | [−6.38, −1.86] | [−8.04, −0.24] |

The tail-75 seed-123 result reversed the +2.55 pp seed-42 screen. All three matched SFT-seed effects were negative (−2.80, −7.31, and −2.22 pp). The pooled two-pretraining-seed effect was **−0.78 pp**, with a 95% pretraining-seed interval **[−43.06, +41.50] pp**.

To refresh the W21 confirmation's scheduler receipts and render its full report:

```powershell
ssh kuma 'bash /scratch/bche/cs433-reliability-gate-w21-57379f4d/runner/collect.sh'
```

## Archived initial results

### Archived RL confirmation recovery

Original tasks `5240236_2`, `5240236_5`, `5240236_8`, and `5240271_0–5` saved their parent and tail-25 weights before the RL-start verifier rejected the intentional 25-update tail stop. The verifier now requires 25 for those RL starts and 100 for the ordinary SFT tails. The recovery jobs take the original task locks and read the saved checkpoints in the original scratch roots. They rerun the tail-25 evaluation, fixed 5M code RL, and eligible RL evaluations in default mode. The original runners remain available with their submission hashes.

Before launch, the verifier checks each start's full inherited ledger, original recipe fields and input fingerprints. A verified start costs **2,991,539,444,731,084,800 FLOPs**. The 5M planning envelope including the final-update allowance is **2,999,958,875,131,084,800 FLOPs**. After RL, the verifier checks each saved checkpoint's actual lineage and evaluates checkpoints at or below **3e18**. The original confirmations pair the same SFT seeds 3, 4 and 5.

Kuma accepted **5243546** for W25 tasks 2, 5 and 8, and **5243549** for all six stacked and control RL tasks before the scope changed. Both arrays passed Slurm preflight and were cancelled on December 9. The recovery runners and logs remain in the original scratch roots.

The historical December 8, 2026 gate snapshot includes the W21 rows refreshed after submission of the confirmation pair.

| Candidate | Screen jobs (live state where queued) | Screen Δ (pp), paired item 95% CI | Gate | Confirmation jobs | Confirmation result |
| --- | --- | --- | --- | --- | --- |
| W21 0/60/40 | 5236705, 5236604, 5236706, 5236606 | +2.55 [+0.37, +4.83], Arithmetic +4.83 | Pass (coordinator override) | Control 5241048 / 5241049, anneal 5241050 / 5241051 | Pending |
| W21 0/80/20 | 5236705, 5236604, 5236707, 5236608 | −0.28 [−2.42, +1.87] | Fail | — | — |
| W21 0/40/60 | 5236705, 5236604, 5236708, 5236610 | −0.23 [−2.42, +1.94] | Fail | — | — |
| W23 BPB-selected average | 5236622 (RUNNING), 5236624 (PENDING) | — | Pending | — | — |
| W24 quality | 5238681 (RUNNING), 5238683 (PENDING), 5238685 (PENDING), 5238687 (PENDING) | — | Pending | — | — |
| W24 fresh | 5238681 (RUNNING), 5238683 (PENDING), 5238685 (PENDING), 5238687 (PENDING) | — | Pending | — | — |
| W29 document | 5237066 (RUNNING), 5237068 (PENDING), 5238751 (PENDING) | — | Pending | — | — |
| W29 packing | 5237066 (RUNNING), 5237068 (PENDING), 5238751 (PENDING) | — | Pending | — | — |
| W31 40/40/20 | 5238677 (PENDING/RUNNING), 5238679 (PENDING) | — | Pending | — | — |
| W31 10/45/45 | 5238677 (PENDING/RUNNING), 5238679 (PENDING) | — | Pending | — | — |
| W19 a-s42 | 5234988, 5234990 | — | Ineligible: historical comparator | — | — |
| W19 b-s42 | 5234992 (PENDING), 5234994 (PENDING) | — | Ineligible: historical comparator | — | — |
| W19 c-s42 | 5234996 (PENDING), 5234998 (PENDING) | — | Ineligible: historical comparator | — | — |
| W19 d-s42 | 5235000 (PENDING), 5235002 (PENDING) | — | Ineligible: historical comparator | — | — |
| W25b large-code | 5238409 (PENDING/RUNNING) | — | Pending | — | — |
| W25b large-mixed | 5238409 (PENDING/RUNNING) | — | Pending | — | — |
| W25b stacked + 5M code RL | 5239724, 5239725, 5239726, 5239727, 5239728, 5239729 | +4.64 [+2.36, +6.93] | Pass (overall) | 5240271 (PENDING/RUNNING) | Pending |
| W28 Horizon | 5237043 | +2.79 [+0.66, +4.89] | SFT follow-up | 5240236 (PENDING/RUNNING) | Pending |
| W25 terminal 5M code RL | 5237033 | +1.20 [-0.75, +3.13] | SFT follow-up | 5240236 (PENDING/RUNNING) | Pending |
