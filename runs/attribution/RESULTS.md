# W32 factorial attribution

**W2 plus the W25b stacked parent and terminal 5M code RL leads the measured eligible fixed endpoints at 43.11%, up from 39.55% at historical tail 75.** The frozen W2 base is the same in both lineages. The stacked parent and tail allocation contribute +2.27 pp, followed by +1.29 pp from RL at the exact start. The +3.56 pp total has a paired item interval of [+1.27, +5.83] pp and a paired SFT-seed interval of [−5.62, +12.73] pp. The maximum terminal ledger across its three seeds is 2.999084409615e18 FLOPs. [Waterfall and full ranking](ATTRIBUTION.md)

For a single checkpoint from that recipe, the public-validation choice is W25b stacked seed 2, RL update 100, scoring 46.02% at 2,999,074,976,536,665,088 FLOPs. Its weights are at /scratch/bche/cs433-rl-in-budget-w25b-stacked-b3686a9d/nanochat/chatrl_checkpoints/stacked-s2/model_000100.pt. [W25b selection and ledgers](../rl-in-budget/RESULTS.md)

W17 A and B reached 38.33% and 40.08% on seeds 1, 2 and 42, respectively −1.23 pp and +0.53 pp against historical W2. Against the first available fresh control, W21 at 35.36%, A is +2.97 pp and B is +4.72 pp. Those cross-study seed intervals span zero. W17 has one independently trained base per arm. The remaining fresh rebuilds will establish how sensitive these gaps are to the control choice. [W17 design and provenance](../pretrain-arith/RESULTS.md)

W28b's stacked SFT reached 39.47% at tail 75, +3.54 pp versus its same-array control. W25b stacked plus RL reached 43.11%, +4.64 pp versus its fresh-parent control plus RL (item [+2.38, +6.94] pp, seed [−6.41, +15.69] pp). W32's fixed-start W2 replay reached 41.02%, +0.27 pp versus historical W25. These same-base contrasts measure post-training and execution. [W28](../sft-parent-d14/RESULTS.md) · [W28b](../sft-parent-d14b/RESULTS.md) · [W25b](../rl-in-budget/RESULTS.md)

## W21 factorial on the fresh pair

**The +2.55 pp math60 pretraining advantage at final SFT tail 75 did not carry over in either terminal mean.** With the original parent and 5M code RL, math60 trails its fresh control by 2.55 pp and the paired item interval is below zero. With the stacked parent and 5M code RL, its mean trails by 1.20 pp and the item interval spans zero. Both paired SFT-seed intervals span zero. The estimates condition on this one pretraining pair.

At the fixed SFT tail 75, W21 0/60/40 warmdown beats its contemporary 20/40/40 control by **+2.55 pp**, 37.91% versus 35.36%. The original W21 paired item interval was [+0.37, +4.83] pp and the W32 recomputation with its common bootstrap seed was [+0.33, +4.81] pp. Both use the same items and seed trio. The paired SFT-seed interval is [−8.89, +13.98] pp. The fresh control sits −4.19 pp below historical W2. W34 is independently testing the pretraining contrast at initialization seed 123. [W21](../pretrain-anneal-d14/RESULTS.md)

| Recipe | Fresh control | Math60 | Math60 minus control (pp) | Paired item 95% (pp) | Paired SFT seed 95% (pp) |
|---|---:|---:|---:|---|---|
| Final SFT at tail 75 | 35.36% | 37.91% | +2.55 | [+0.33, +4.81] | [−8.89, +13.98] |
| Original parent → tail 25 → terminal 5M code RL | 39.85% | 37.30% | −2.55 | [−4.84, −0.26] | [−14.23, +9.13] |
| Stacked parent → tail 25 → terminal 5M code RL | 43.07% | 41.87% | −1.20 | [−3.65, +1.29] | [−6.91, +4.51] |

Relative to final SFT tail 75, the pretraining × recipe interaction is **−5.10 pp** for original plus RL (item [−8.05, −2.13], seed [−15.95, +5.76]) and **−3.75 pp** for stacked plus RL (item [−7.09, −0.44], seed [−20.84, +13.34]). Stacked plus RL improved both bases over their own SFT reference, by +7.71 pp on the fresh control and +3.96 pp on math60. These interactions include the change to the tail-25 allocation and any parent change. Within the exact-start comparisons, RL itself changed the original lineage by +0.01 pp on control and +1.39 pp on math60, and the stacked lineage by +2.00 pp and +2.18 pp. [Full contrasts](ATTRIBUTION.md)

The W25 arm reuses each W21 lineage's actual tail-25 weights. The stacked arm starts from the matching catalog-verified base weights. It trains 1,416 parent updates at sequence length 256, microbatch 24 and batch 384, with the 1,416-update horizon and original parent mixture and initial LR fraction. Its unchanged 192-position tail uses the 150-update horizon and stops at update 25. Both arms run the frozen 5M-code RL pipeline and save the exact-start validation, updates 25 and 50, and the terminal checkpoint as separate readouts. The two new recipes complete the 2×3 factorial against the cataloged SFT reference. W32 tests whether the warmdown gain carries through either post-training recipe and estimates the interaction by subtracting their matched response on the fresh control.

| Kuma array | Recipe | Task routing | Final state |
|---|---|---|---|
| 5241037 | Original W25 | Tasks 0/1 seed 1, 2/3 seed 2, 4/5 seed 42. Even tasks are control and odd tasks math60. | Six completed, exit 0:0. Elapsed 20:10–22:45. |
| 5241038 | Stacked + W25 | Same routing. | Six completed, exit 0:0. Elapsed 49:53–56:42. |

Scratch is /scratch/bche/cs433-attribution-w21-ctx_3b7e303f9f86. The CPU preflight matched both original base hashes to the catalog and checked the six original parent and tail-25 lineages. Each tail-25 start cost 2,991,539,444,731,084,800 FLOPs. Collection recomputed all **49** saved RL ledgers from checkpoint metadata and checked the twelve terminal models and official validation outputs against them. Every saved ledger met the strict 3e18 cap. The largest was **2,999,136,432,279,609,344 FLOPs** for original plus RL, math60 seed 2 at update 101. All twelve terminal checkpoints reached at least 5M code tokens. The original summaries, predictions and checkpoint metadata are cataloged under the existing [control](../../results/pretraining/bases/anneal-d14/control/) and [math60](../../results/pretraining/bases/anneal-d14/math60/) base folders.

The cataloged reference and inherited original tail-25 lineages use default-mode SFT on both bases. Both stacked arms were submitted in default mode before the W27 instruction and keep that matched setting. Both arrays use the pinned Kuma trainer stack and L40S. Future unsubmitted paired SFT runs use W27 strict mode on both arms. [W27 settings](../deterministic-training/RESULTS.md)

## Design

For matched control and candidate bases C and A, R0 is the frozen final SFT recipe at tail 75. Each additional recipe Rj is a fixed level measured on both bases with SFT seeds 1, 2 and 42 and identical official item IDs.

| Component | Contrast |
|---|---|
| Base change at the reference recipe | Y(A,R0) − Y(C,R0) |
| Recipe change on the control base | Y(C,Rj) − Y(C,R0) |
| Interaction | [Y(A,Rj) − Y(A,R0)] − [Y(C,Rj) − Y(C,R0)] |
| Total change from the matched anchor | Y(A,Rj) − Y(C,R0) |

The first three terms add to the total. When the contemporaneous control differs from the historical W2 checkpoint, the waterfall includes the historical-to-fresh control bridge. That bridge captures reproducibility and execution differences.

The design treats tail 25 plus terminal 5M code RL and the reference tail 75 as distinct recipes. Evaluation of the exact tail-25 start separates allocation from RL. With a changed parent, its SFT-only tail 75 supplies another recipe level. The terminal checkpoint must finish the declared token dose and pass the strict measured ledger cap for all three seeds. Earlier evaluations enter the peak table separately from the fixed-endpoint ranking. All lineages use the official solver, frozen tokenizer and frozen catalog training sources.

## Missing cell plan

| Study | Reference screen | Next factorial cells |
|---|---|---|
| W17 A/B | Fixed tail 75 on seeds 1, 2 and 42 versus historical W2 and comparable fresh W2 rebuilds as they finish. Preserve the five-seed sensitivity result. | Defer pending fresh-control evidence. Use the exact selected W17 base and a prespecified comparable fresh control. Train the same parent and RL geometry on both. |
| W18 A/B, W19 optimizer/shape, W23 averaging, W24 fresh/quality, W29 document/packing, W31 mixture | Fixed tail 75 versus the study's contemporaneous control. Include targeted effects and exact source and ledger provenance. | When a three-seed improvement or a large target-subset gain justifies transfer, run the supported post-training recipe on the candidate and matched control. Reuse a cell when its weights, recipe and endpoint match the plan. |
| W12 d12 | Use its d12 matched control and fixed SFT endpoint. | Cross within d12 and plan compute from its actual model and ledger. Report the bridge to historical W2 d14 separately when comparing scores. |

Use W28b's stacked parent and the W25 5M code-RL endpoint when the W2 combined recipe is supported. The original W25 5M allocation is the current verified comparator. Keep the SFT-only endpoint and exact RL start for each base. Use a fresh scratch root for each separately staged pair. If a base job is active, submit that base's SFT/RL jobs with a Slurm afterok dependency on the generating job and verify checkpoint hashes, architecture and ledger before training. Allow 30–60 minutes of execution per SFT/RL cell and 80 minutes of wall time. Recompute the plan from checkpoint metadata for changed shapes and weight averaging.

### Fresh-control comparability

| Control | Pretraining / SFT Slurm IDs | Layout and execution scope |
|---|---|---|
| W21 | 5236705 / 5236604 | Four L40S ranks, 32 sequences per microbatch per rank. The constant-mixture arm uses the anneal adapter with no quota reset. Its first full update matched the native loader preflight. |
| W24 | 5238681 / 5238683 | Fresh W2-corpus control first in the shared four-L40S allocation, followed by Quality and Fresh. Same wrapper across its SFT arms. |
| W29 | 5237066 / 5237068 | Four-rank native crop-and-pack control in shared allocation. The control uses the original forward path. |
| W31 | 5238677_0 / 5238679_0–2 | Fresh native four-rank W2 control, fixed corpus and warmdown, with control cursor checks against W2. |

W17 used four L40S ranks, device batch 32, 4,737 updates and the historical final-d14 SFT wrapper. Before promoting a fresh comparison, check actual GPU/rank and batch geometry, code and frozen data and solver hashes, base checkpoint identity, and driver and PyTorch/CUDA receipts. Keep adapter and runtime differences visible per cohort. Compare W17 with each eligible distinct control using shared items and seeds. Summarize the equal-weight control mean, between-control spread and leave-one-control-out means for comparable cohorts. Collect materially different layouts, architectures and SFT implementations as separate sensitivity rows. One control per environment cannot identify environment offsets. A favorable pooled contrast remains observational. [W22 repeatability evidence](../variance-audit/RESULTS.md)

## Jobs and preflight

Scratch root is /scratch/bche/cs433-attribution-ctx_e6d3fb22bca5. The CPU preflight checked the tokenizer, protected code and data hashes, W2 and W17 A ledger ancestry, and the six tail-25 checkpoints. It derived 1,139,543,640 FLOPs per position, 2,991,539,444,731,084,800 FLOPs through tail 25 and a nominal 2,999,231,364,301,084,800 FLOPs for the 5M recipe. Actual RL rollout and update FLOPs are read from every saved ledger. Any over-cap endpoint is **SCOUTING ONLY, not submittable**.

| Array | Tasks | Latest verified disposition |
|---|---|---|
| 5239742 | 0, 2, 4 · W2 on seeds 1, 2, 42 | All three completed with exit code 0:0. Terminal mean 41.02%. Every saved RL ledger met the cap, and the maximum was 2.999161217041e18 FLOPs. |
| 5239742 | 1, 3, 5 · W17 A on seeds 1, 2, 42 | Withdrawn while queued on coordinator direction. Zero W17 A tasks started. |

Each W2 task evaluated an archived W25 tail-25 checkpoint and ran the same 5M code RL recipe. The W2 replication measures RL execution variation at fixed SFT weights. The W25b control and stacked jobs independently tested freshly trained W28b parents and were collected read-only.

## Pending

- W17 control sensitivity beyond the first eligible control, W21. W24/W29/W31 remain pending.
- W17 factorial and interaction. Candidate cells are deferred. A single base pair supports checkpoint-conditional contrasts.

## Collection

Run from the repository root in PowerShell with NumPy available.

~~~powershell
$scratch = '/scratch/bche/cs433-attribution-w21-ctx_3b7e303f9f86'
ssh kuma "bash $scratch/runner/collect.sh"
scp "kuma:$scratch/snapshot.tar.gz" runs/attribution/snapshot.tar.gz
New-Item -ItemType Directory -Force runs/attribution/snapshot | Out-Null
tar -xzf runs/attribution/snapshot.tar.gz -C runs/attribution/snapshot
python runs/attribution/stage_catalog.py
python results/pretraining/build_index.py
$env:PYTHONIOENCODING = 'utf-8'
python runs/attribution/report.py markdown | Set-Content -Encoding utf8 runs/attribution/ATTRIBUTION.md
~~~

Inspect one pair independently with the same snapshot.

~~~powershell
python runs/attribution/report.py pair 'W17 B / final SFT 75' 'W2 / final SFT 75'
~~~

Add an exact catalog selector or study stem per cell in [cells.json](cells.json) and declare its matched endpoints in a factorial. A catalog selector fixes the base ID and uses a recipe regex with a named seed group. A study stem identifies the summary and prediction files and can pin the evaluator model tag. The report rejects mismatched item IDs, macro scores, official configurations and ledgers. Incomplete three-seed panels remain pending.
