# Pretraining research questions

All task scores below use the same 638 public validation problems. Read across SFT recipes to follow a frozen base. Compare bases within one recipe to study a pretraining change.

## How the score went up

Validation score after each experiment, in order. Steps 3–8 average SFT seeds 1, 2 and 42. Step 9 averages six SFT seeds.

1. Course baseline, d12 FineWeb: **7.86%**
2. Full budget, d12 FineWeb, original SFT: **6.67%**
3. Same base, Marin sl192 SFT: **24.28%**
4. Pretraining mixture 20/40/40 FineWeb/FineMath/CodeParrot, d12: **29.12%**
5. Same mixture, d14: **32.30%**
6. Same base, SFT Combo B (double pass + calculator tail): **38.10%**
7. Same base, Combo B with tail LR fraction 0.4, update 75: **39.55%**
8. Same base, tail update 25 then 5M tokens of code RL, within 3e18: **40.75%** (RL is now out of scope; see below)
9. Same base, stacked SFT parent, tail update 25: **41.80%** across SFT seeds 1, 2, 42, 3, 4 and 5, against **37.60%** for the paired control

## Current best recipe and what is reliable (2026-12-09)

**Scope.** The submission is pretraining + SFT only, with no RL. Its total training compute is at most 3e18 FLOPs on the strict ledger, without the 5% tolerance. The SFT-only scores use the 638 public validation problems and average seeds 1, 2 and 42 unless stated otherwise. The validation suite was used only for evaluation, recipe selection and checkpoint selection, never for training. The mandatory decontamination removed five MBPP rows and one TinyGSM row from the reference SFT mixture.

**Recipe.** The recipe uses the unchanged course scripts with different arguments. `scripts/chat_sft.py` gains only `--seed` and `--stop-after`, so that it can stop early on a longer LR schedule.

| Stage | Settings | FLOPs |
|---|---|---:|
| Pretraining (`scripts/base_train.py`) | d14 (896 wide, ~399M params), context 1,024, mixture 20/40/40 FineWeb/FineMath/CodeParrot, 4,737 updates × 512 × 1,024 tokens, warmdown 0.25, seed 42, four L40S | ~2.83e18 |
| SFT parent (stacked) | From base step 4,737, fresh optimizer, `--max-seq-len 256 --batch-size 384 --device-batch-size 24 --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | ~0.159e18 |
| SFT tail | From the parent, fresh optimizer, `--max-seq-len 192 --batch-size 512 --device-batch-size 32 --num-iterations 150 --stop-after 100 --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --mixture gsm8k:16,mbpp:8,tinygsm:0.125`, checkpoint at update 25 | ~0.003e18 |
| Total | | **2.9915e18** |

The stacked parent uses 256-position rows at the same positions per update and ends its LR schedule at update 1,416. [W28b launcher](../../runs/sft-parent-d14b/run.sh)

**Evidence status.** A change counts as confirmed when a fresh-seed repeat reproduces at least half of the original paired effect.

| Change | Status | Evidence |
|---|---|---|
| Stacked SFT parent | **Confirmed at tail 25** | W34 selected tail 25 by the six-seed mean minus one standard error. At that checkpoint stacked scored **41.80% vs 37.60%** (+4.20 pp), while the fresh-seed repeat at fixed tail 75 was −1.57 pp. [W34](../../runs/reliability-gate/RESULTS.md) |
| Tail LR fraction 0.4 | Single screen | +4.44 pp against Combo B on one base. [Final SFT search](../../runs/sft-final-d14/RESULTS.md) |
| 0/60/40 warmdown anneal | **Refuted** | +2.55 pp on pretraining seed 42 and −4.11 pp on seed 123 (item [−6.28, −1.93]). [W21](../../runs/pretrain-anneal-d14/RESULTS.md) · [W34](../../runs/reliability-gate/RESULTS.md) |
| SFT parent at 256 positions alone | Not reproduced | +3.44 pp (W28), then −0.89 pp (W28b). [W28](../../runs/sft-parent-d14/RESULTS.md) · [W28b](../../runs/sft-parent-d14b/RESULTS.md) |
| Tail-only interventions | No effect | [W20](../../runs/sft-tail-interventions/RESULTS.md) · [W36](../../runs/train-infer-consistency/RESULTS.md) |
| Strict deterministic SFT | Adopted for paired comparisons | Byte-identical parents, 14% slower, +0.19 pp against fresh default-mode parents. [W27](../../runs/deterministic-training/RESULTS.md) |

**Noise.** Two rebuilds of the same pretraining recipe differ by 6.9–9.3 pp, because GPU nondeterminism makes runs diverge within a few updates ([W22](../../runs/variance-audit/RESULTS.md)). Fresh rebuilds of the W2 lineage score about 35–37% with the earlier SFT recipe, against 39.55% for the archived lineage. One pretraining pair is therefore only a screen. SFT-seed effects of several points are also common, mostly on Arithmetic.

**Where the remaining points are.** At the reference recipe the subsets score about 46–62% on Arithmetic, 34–39% on GSM8K Easy, 57–70% on Python Math and 3–6% on MBPP Easy. MBPP failures are mostly a matter of code competence (91% wrong answers, runtime errors or syntax errors), not format ([W37](../../runs/mbpp-lift/RESULTS.md)). At 192 positions the SFT loader cuts the end of 22% of MBPP rows and 70% of TinyGSM rows.

**Recent screens**

- W37 Magicoder at 512 positions scored **43.45% and 43.20% vs 38.66%** at tail 75. Both doses gained over 3 pp on MBPP Easy, with overall paired item intervals above zero and seed intervals spanning zero. [W37](../../runs/mbpp-lift/RESULTS.md), [Magicoder follow-up](../../runs/mbpp-lift/magicoder512/RESULTS.md)
- W38 Stack512 gained **+1.37 pp on W2** and **+1.70 pp on the seed-123 base** against stacked at tail 75, with both paired item intervals spanning zero. Cut10 and cut20 reallocation scored 39.34% and 37.05% against the fresh full-length control at 34.17%. [W38](../../runs/sft-redesign/RESULTS.md)
- W39 retain and targeted lost **3.47 pp** and **2.22 pp** under the original tail-75 recipe. Targeted gained **1.42 pp** at stacked tail 25 with an item interval spanning zero, and seed 123 had zero SFT arrays. [W39](../../runs/pretrain-sft-only/RESULTS.md)
- W17 arithmetic-dense pretraining (`A` 36.37%, `B` 37.37% vs W2 37.71% five-seed primary mean; tail 75: 35.60%, 38.33% vs 38.36%) did not clear the +3 pp gate. [W17](../../runs/pretrain-arith/RESULTS.md)
- W19 optimization (half batch `a-s42` 38.64%, matrix LR 0.03 `b-s42` 34.95%, LR 0.014 `c-s42` 32.48%, 13×912 `d-s42` 34.26% vs W2 38.63% nine-eval screen) all stopped after screening. [W19](../../runs/pretrain-opt-d14/RESULTS.md)
- W23 weight averaging (`mean600` 32.25% vs `raw` 32.20% at tail 75, +0.05 pp, item [−2.21, +2.30]) showed no gain on a single-GPU W2 trajectory. [W23](../../runs/pretrain-weight-avg/RESULTS.md)
- W24 data budget (`quality` 32.03%, `fresh` 33.11% vs fresh `control` 38.93% at tail 75) lost 6.90 pp and 5.82 pp. [W24](../../runs/pretrain-data-budget/RESULTS.md)
- W29 document-aware pretraining (`document` 36.62%, `packing` 34.83% vs fresh `control` 38.42% at tail 75) lost 1.80 pp and 3.59 pp. [W29](../../runs/pretrain-doc-packing/RESULTS.md)
- W31 constant mixtures (`40/40/20` 35.71%, `10/45/45` 36.22% vs fresh `20/40/40` 35.37% at tail 75) showed no reliable separation (item CIs cross zero). [W31](../../runs/pretrain-mixture-d14/RESULTS.md)

**In progress.** W35 architecture (pilot selected `soft-qk`; both `w2` and `soft-qk` 4,737-update bases finished, SFT arrays `5240557` and `5240561` failed at launch on `torchrun` `--run` ambiguity). [W35](../../runs/pretrain-architecture/RESULTS.md)

Pretrained base: `/scratch/bche/results/checkpoints/pretraining/fullbudget-mixture/d14-20-40-40-s42/base/model_004737.pt`

SFT checkpoint (stacked, seed 1, 42.23%): `/scratch/bche/results/checkpoints/sft/fullbudget-mixture/d14-20-40-40-s42/w34-stacked-s1-t25/model_000025.pt`

Tokenizer: `/scratch/bche/results/checkpoints/pretraining/fullbudget-mixture/d14-20-40-40-s42/tokenizer/`

## Which pretraining improvements carry over to Marin SFT?

The bases below received 2,457 pretraining updates under the same compute budget. Each row follows the same weights through two downstream recipes.

| Pretraining recipe | Fixed-147 SFT | Marin sl192 SFT |
|---|---:|---:|
| FineWeb, matrix LR 0.02 | 9.66% | 22.70% |
| 60% FineWeb / 40% FineMath, matrix LR 0.02 | 11.34% | 25.49% |
| 60% FineWeb / 40% FineMath, matrix LR 0.01 | 11.70% | 22.86% |
| 20% FineWeb / 40% FineMath / 40% CodeParrot, cooldown 0.25 | 11.71% | 25.64% |
| Front-loaded FineMath, 60% FineWeb / 40% FineMath | 12.34% | 25.33% |

Replacing 40% of FineWeb with FineMath at matrix LR 0.02 gained 1.68 percentage points under fixed-147 and 2.79 under sl192. The paired 95% item interval for the latter gain was −0.33 to +5.89 points. Halving the pretraining matrix LR on the same 60/40 mixture reversed the ranking across SFT recipes. For the transfer comparison the effective SFT matrix LR was matched across all five sl192 runs.

Marin's archived sl192 scored 26.02%. Our replay on his earlier 2,394-step FineWeb base scored 25.75%. Its lead over the 2,457-step short-cooldown base was 0.115 points (paired 95% interval −3.311 to +3.510). [Original evaluation](../../sl192.json) · [Replay, matched optimizer settings and full ranking](../../runs/pretraining-cooldown/marin-integration/ranking/RANKING.md)

## How should a fixed training budget be split?

The original baseline scored 7.86%. Under the fixed-step recipe, eight allocations at 2,604 total updates peaked at 9.66% with 147 SFT updates (5.65% of training FLOPs). At the full budget, three allocations at 7,394 updates peaked at 6.67% with 417 SFT updates (5.64%). These sweeps used the earlier SFT recipe. [Allocation figure](figures/validation-scores-by-allocation.png) · [All allocation scores](runs.csv)

## Which training data help, and does the effect repeat?

At fixed SFT, replacing 40% of FineWeb with FineMath raised the score for both tested initializations: 9.66% to 11.34% at seed 42 and 8.04% to 11.21% at seed 123. In the four-arm substitution study, adding CodeParrot to the FineMath mixture changed the seed-42 score from 11.34% to 10.92%. The interaction interval included zero. The reports also compare base checkpoints on identical held-out FineWeb text. [Mixture screen](../../runs/pretraining-mixture/RESULTS.md) · [Single-source substitutions and interaction](../../runs/pretraining-factorial/RESULTS.md) · [Second initialization](../../runs/pretraining-seedcheck/RESULTS.md)

## How sensitive are the results to optimization and data order?

- **Peak matrix learning rate.** On the same 60/40 mixture, rates of 0.01, 0.02 and 0.04 scored 11.70%, 11.34% and 9.80% under fixed-147 SFT. Each pairwise item interval included zero. [Learning-rate experiment](../../runs/pretraining-matrix-lr/RESULTS.md)
- **Cooldown duration.** Shortening cooldown from 65% to 25% of pretraining changed the fixed-SFT score by −0.35 points on FineWeb and +0.78 points on 20/40/40. [Cooldown experiment](../../runs/pretraining-cooldown/RESULTS.md)
- **Curriculum order.** The front-loaded and late-loaded FineMath arms target equal packed-token exposure. After fixed SFT the front-loaded arm scored 12.34% and the late-loaded arm 10.99%. Their paired difference was +1.35 percentage points (95% item interval −1.45 to +4.14). All eight rank/source packed-stream digests matched. [Results](../../runs/pretraining-curriculum/RESULTS.md). [Curriculum design](../../runs/pretraining-curriculum/README.md)

## Does domain mixing help at full budget?

On the 6,977-update FineWeb d12 base, Marin sl192 averaged 24.28% across SFT seeds 1, 2 and 42. Mixed d12 and d14 averaged 29.12% and 32.30%. With warmdown matched at 0.25, mixed d12 gained 6.02 percentage points over FineWeb d12 (23.10%). The paired item and SFT-seed 95% intervals were [+4.09, +7.98] and [+3.63, +8.42] points. [Full-budget replay](../../runs/fullbudget-sl192/RESULTS.md) · [Seed and checkpoint study](../../runs/fullbudget-sl192-seeds/RESULTS.md) · [Mixed bases](../../runs/fullbudget-pretrain/RESULTS.md) · [Matched warmdown](../../runs/fullbudget-pretrain-wd/RESULTS.md)

With Combo B at tail update 75, d12 mixtures 100/0/0, 60/40/0, 40/40/20 and 20/40/40 scored 28.68%, 32.98%, 32.34% and 28.56% over the same three SFT seeds. The 60/40/0 gain over FineWeb was +4.30 points (paired item [+2.03, +6.50], seed [+1.19, +7.40]). At update 100 the four means were 30.28%, 30.94%, 29.55% and 29.97%. [Full-budget mixture sweep](../../runs/pretrain-mixture-full/RESULTS.md)

## Which depth works best at matched pretraining compute?

With 20/40/40 pretraining and Combo B, d10, d12, d14 and d16 averaged 31.64%, 28.56%, 35.11% and 35.97% at tail update 75. At update 100 they averaged 29.74%, 29.97%, 38.10% and 35.21%. The d14 lead over d16 at update 100 was +2.89 points (paired item [+0.63, +5.14], seed [−0.73, +6.51]). Each depth uses one pretraining seed and three SFT seeds. The affordable parent SFT length varies by depth. [Size sweep](../../runs/pretrain-size/RESULTS.md) · [d12 and d14 Combo B controls](../../runs/base-selection/RESULTS.md)

## Does the d14 result repeat across pretraining seeds and mixtures?

Under the final low-tail-LR recipe at update 75, W2 20/40/40 seed 42 averaged 39.55%, the seed-123 repeat 36.18%, and 60/40/0 seed 42 31.97%. Relative to W2, the repeat changed the score by −3.38 points (paired item [−5.53, −1.20], seed [−5.26, −1.49]). The 60/40/0 change was −7.59 points (paired item [−9.87, −5.26], seed [−15.37, +0.20]). At update 100 the three means were 38.31%, 36.25% and 33.51%. [d14 seed and mixture check](../../runs/pretrain-d14-check/RESULTS.md)

## Do warmdown and data annealing help at full budget?

Shortening FineWeb warmdown from 0.65 to 0.25 changed sl192 by −1.18 points (paired item [−2.98, +0.66], seed [−6.39, +4.04]). Switching the 20/40/40 mixture to 0/60/40 during warmdown raised the Combo B update-75 mean from 28.56% to 31.06% over three SFT seeds (paired item [+0.29, +4.75], seed [−2.33, +7.33]). At update 100 the means were 29.97% and 30.29%. The annealed base reached 33.20% at update 75 with tail initial LR fraction 0.4. [Matched warmdown](../../runs/fullbudget-pretrain-wd/RESULTS.md) · [Data annealing](../../runs/pretrain-schedule/RESULTS.md)

## Does selecting FineWeb documents help?

On mixed d12 bases, rule-based selection, classifier selection and unfiltered W2 averaged 37.07%, 35.68% and 28.56% at Combo B tail update 75, and 40.26%, 32.71% and 29.97% at update 100. At update 100 the rule led the classifier by 7.55 points (paired item [+5.27, +9.83], seed [+1.18, +13.92]). The rule-based seed-42 score at update 100 was 43.53%, the highest individual validation score in this catalog. The two selection arms use the same candidate pool. The W2 comparison also changes the candidate shard count. [FineWeb selection](../../runs/pretrain-selection/RESULTS.md)

## Which final SFT recipe works best on the W2 d14 base?

Reducing tail initial LR fraction to 0.4 gave the highest three-seed recipe mean, 39.55% at update 75. It gained +4.44 points over Combo B at update 75 (paired item [+2.39, +6.51], seed [+0.91, +7.98]) and +1.46 points over Combo B at update 100 (paired item [−0.64, +3.59], seed [−2.86, +5.77]). At update 100, lowering the parent LR or adding broad Magicoder yielded 31.60% and 37.03%, compared with 38.10% for Combo B. [Final SFT recipe search](../../runs/sft-final-d14/RESULTS.md)

**Best checkpoint for the selected d14 recipe.** `/scratch/bche/cs433-sft-final-d14-9796ab9/nanochat/chatsft_checkpoints/t-s1/model_000075.pt` scored 40.30% at 2.997140529630413e18 training FLOPs. The recipe averaged 39.55% over seeds 1, 2 and 42. It uses `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14/model_004737.pt`.

## Does warmdown data annealing help at d14 against a contemporaneous control?

All four arms were rebuilt together in W2's native four-rank layout with the same seed and the fixed final SFT recipe. Switching the warmdown mixture to 0/60/40 averaged 37.91% at tail 75, against 35.36% for the fresh 20/40/40 control: +2.55 points, paired item 95% [+0.37, +4.83]. The gain was +2.49 at tail 50 and +2.50 at tail 100, matching W11's +2.50 at d12. The 0/80/20 and 0/40/60 anneals averaged 35.07% and 35.13%. The fresh control was 4.19 points below the historical W2 lineage, which calibrates the size of rebuild variation. [d14 annealing](../../runs/pretrain-anneal-d14/RESULTS.md)

The W32 factorial carried both bases through the in-budget RL recipes. The 0/60/40 advantage reversed. Under original+RL the anneal scored 37.30%, against 39.85% for the control: −2.55 points, paired item 95% [−4.84, −0.26]. Under stacked+RL it scored 41.87% against 43.07%: −1.20 points, item [−3.65, +1.29]. Most of the loss is on Arithmetic, where the anneal reached 49.83% and the control 58.67% under stacked+RL. A single pretraining pair cannot settle this. The anneal gain is therefore confined to SFT-only endpoints and is not a submittable improvement. On this fresh base, stacked+RL reproduced the W2 result of 43.11% at 43.07%. [Attribution](../../runs/attribution/ATTRIBUTION.md)

The W34 seed-123 repeat did not confirm the anneal at the SFT-only endpoint. The 0/60/40 arm scored 34.24% at tail 75, against 38.35% for its fresh matched control: −4.11 points, paired item 95% [−6.28, −1.93]. Across the two pretraining seeds the effect is +2.55 and −4.11, so warmdown annealing is not a reliable gain. [Reliability gate](../../runs/reliability-gate/RESULTS.md)

## Which part of the FineWeb selection rule matters, and does MBPP-style code selection help?

At d12 with Combo B tail 75 over SFT seeds 1, 2 and 42, a seeded random quarter of the same ten FineWeb shards averaged 38.51%, the quality-only ranking 31.36% and the marker-only ranking 29.66%, compared with 37.07% for the full W10 rule. The rule's d12 advantage over unfiltered W2 therefore does not come from its marker or quality components on their own. [FineWeb selection ablation](../../runs/pretrain-selection-ablation/RESULTS.md)

At d14, replacing W2's CodeParrot with MBPP-style selected files averaged 30.21% (arm A) and 31.31% (arm B) at tail 75, against 39.55% for the historical W2 lineage. W18 has no contemporaneous control, and rebuilds of the W2 recipe have scored 6.9 to 9.3 points below the historical lineage (runs/variance-audit), so these differences mix the selection effect with rebuild variation. [MBPP-style CodeParrot selection](../../runs/pretrain-code-select/RESULTS.md)

## Do targeted SFT tail changes help on the W2 d14 parent?

Three tail-only changes from the d14 failure analysis were tested on the same W2 parents, along with a control rerun in the same array. At tail update 75 the control rerun averaged 40.18%. Complete-program MBPP at 4.3% of tail targets averaged 38.49%, extra short calculator GSM8K rows 37.56%, and 256-position rows 37.89%, with paired changes of −1.69, −2.63 and −2.29 points. The control rerun matched the historical final recipe within 0.7 points at every tail step, so tail-only reruns from a fixed parent are nearly reproducible. Quadrupling MBPP tail exposure did not raise MBPP Easy. [SFT tail interventions](../../runs/sft-tail-interventions/RESULTS.md)

## Does RL fit in the budget and help?

Starting RL from the final recipe's tail update 25 leaves room for 5M code RL tokens under 3e18 (largest ledger 2.99915e18). Over SFT seeds 1, 2 and 42 this lineage averaged 40.75%, +0.86 points over its matched start (item 95% [−0.21, +1.93]) and +1.20 over the 39.55% recipe. From tail 50, 3.2M tokens averaged 39.37%, +1.34 over its start (item [+0.28, +2.38]). All six seed differences against the matched starts were zero or positive. The best single checkpoint, seed 42, scored 43.53%. [In-budget RL](../../runs/rl-in-budget/RESULTS.md)

## Can the parent SFT stage or Arithmetic-like rows improve the W2 d14 recipe?

**Confirmed SFT recipe (W34).** The stacked parent uses 256-position rows and a 1,416-update LR horizon, so the parent warmdown completes, at matched positions per update. It replicated on fresh SFT seeds 3, 4 and 5 from the W2 base at tail 25: 42.31% against 37.59% for the same-array control, +4.72 points, paired item 95% [+2.63, +6.79]. The original seeds 1, 2 and 42 gave +3.99 at tail 25 and +3.54 at tail 75. No RL is involved. [Reliability gate](../../runs/reliability-gate/RESULTS.md)

At tail 75, a same-array parent control averaged 36.79%. A parent schedule horizon matched to its 1,416 updates averaged 39.58% (+2.79, item [+0.66, +4.89]), 256-position parent rows 40.24% (+3.44, item [+1.21, +5.68]) and a complete-row rebalanced mixture 32.27% (−4.52). Relative to the archived 39.55% recipe the two positive arms are within one point. [Parent SFT recipe](../../runs/sft-parent-d14/RESULTS.md)

Adding catalog GSM8K rows with subtraction or compound calls, or short MetaMathQA computations, to the tail lowered the score by 2.85 and 3.86 points against a 40.56% control, despite tripling accuracy on negative-result subtraction. [Arithmetic format selection](../../runs/sft-arith-format/RESULTS.md)

## What do the data and error audits explain?

The near-duplicate audit estimated that filtering affected 1.16% of FineMath tokens, below the prespecified 2% threshold for launching the GPU comparison. In the downstream error audit, both archived Marin runs solved zero of 91 MBPP Easy questions, while solving 131 and 114 of 200 Python Math questions. Many saved failure records do not identify a specific cause. [FineMath filtering audit](../../runs/pretraining-filter/RESULTS.md) · [SFT error analysis](../../runs/sft-failure-audit/REPORT.md)

## Experiment design and hyperparameters

[Training recipes and study-by-study controls](methods.md) lists the exact step allocations, hyperparameters, source commits and reproduction commands.

## Checkpoints and results

Use [runs.csv](runs.csv) to find an evaluation by study, base and SFT recipe. Follow its repository-relative paths to the original summary and available predictions. Join its `base_id` to [checkpoints.csv](checkpoints.csv) for the Kuma weight directory, training metadata and SHA-256 digest. Base-only, fixed-147 and sl192 scores are separate evaluations. The archived team references are linked under their original filenames.


## Adding a result

For an existing base, add the evaluator summary, per-item outputs and (for SFT) final checkpoint metadata to its existing folder. Then run `python results/pretraining/build_index.py` and commit the files and regenerated tables. [Naming and new-base instructions](methods.md#adding-a-base-or-evaluation)
