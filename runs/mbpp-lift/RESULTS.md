# W37 MBPP Easy failure taxonomy and paired intervention screen

**Magicoder at 512 positions raised tail-75 overall accuracy to 43.45% and 43.20% versus 38.66% for its matched control.** Both doses improved MBPP Easy by over 3 pp. The paired item intervals excluded zero and the paired seed intervals crossed zero. The 384-position tail and 10/40/50 pretraining each had a lower primary overall mean than their own control. [Magicoder dose screen](magicoder512/RESULTS.md)

At tail 75, the archived W2 final recipe passed **14 of 273 MBPP Easy seed-item trials (5.13%)**. The earlier CPU replay classified the 259 failures as 99 wrong answers, 73 runtime errors, 68 syntax or compile errors, 9 wrong signatures, 2 wrong or missing names, 8 likely truncations at the generation limit, and 0 failures attributable to empty or malformed retained text. Implementation and syntax failures account for 240 of 259 failures. The W37 replay covers all three archived cohorts at the predeclared tail-75 endpoint and uses seeds 1, 2 and 42. [Earlier item-level W2 replay](../failure-analysis-d14/RESULTS.md)

| Primary result at tail 75 | W2 final | W28 control | W28b control |
|---|---:|---:|---:|
| Pass | 14 | 9 | 15 |
| Empty or invalid retained format | 0 | 0 | 0 |
| Wrong or missing function name | 2 | 3 | 3 |
| Wrong signature | 9 | 12 | 12 |
| Syntax or compile error | 68 | 61 | 63 |
| Probable truncation at generation limit | 8 | 11 | 10 |
| Runtime error, including timeouts | 73 | 65 | 80 |
| Wrong answer | 99 | 112 | 90 |
| Hit generation limit, any verdict | 15 | 14 | 13 |

The taxonomy covers 819 official seed-item receipts, including 781 failures. Wrong answers, runtime exceptions and syntax errors account for 711 of those failures (91.0%). The final recipe is similar to both fresh controls on this breakdown, supporting a test of code competence alongside the measured training truncation. The score table uses the corresponding three-seed official receipts.

| Archived tail-75 cohort | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|
| W2 final | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% |
| W28 fresh control | 36.79% | 45.67% | 35.37% | 62.83% | 3.30% |
| W28b fresh control | 35.93% | 46.33% | 35.37% | 56.50% | 5.49% |

The official solver extracts the first fenced block, accepts an open fence, and falls back to the full completion. The official evaluator then extracts the solver output again and runs the full validation tests. The archive saves the solver output and evaluator extraction, so raw missing fences and discarded prose cannot be counted. W37 checks the archived extraction and uses the archived pass verdicts. It parses and compiles failed outputs before replaying executable failures with the official test wrapper, memory limit and timeout. The first attempt to replay all checkpoints also reran archived passes. It encountered a CPU timeout on an archived pass and was superseded by the primary-endpoint replay. It marks probable truncation when a cap hit accompanies a syntax error in the last three retained lines. Cap hits are recorded separately because a generation can end at the limit with valid syntax or an earlier failure.

## What the SFT loader sees

The loader renders up to 193 IDs at 192 input positions because the shifted target needs one more ID. Counts below are over unique built training rows, before repeats and packing. Code-body cuts refer to the end of the first fenced block, including the newline before its closing fence. SmolTalk has multiple turns and varied instructions. Its code count covers the first assistant message, and 8,526 rows contain a fence there. An end-of-turn loss counts any assistant end cut from the full conversation.

| Built source | Rows | End-of-turn lost at 192 | First fenced code body cut at 192 | Any row cut at 256 | Any row cut at 384 | Supervised positions kept, 192 / 384 |
|---|---:|---:|---:|---:|---:|---:|
| MBPP | 446 | 100 (22.42%) | 95 | 46 | 3 | 83.03% / 97.97% |
| TinyGSM | 300,000 | 211,190 (70.40%) | 204,131 | 102,823 | 14,862 | 67.26% / 98.14% |
| Magicoder, whole catalog Python build | 37,784 | 37,743 (99.89%) | 37,299 | 37,549 | 35,370 | 0.87% / 21.97% |
| Magicoder Code | 543 | 522 (96.13%) | 460 | 441 | 213 | 21.72% / 75.22% |
| Magicoder Broad | 613 | 593 (96.74%) | 529 | 487 | 0 | 27.29% / 100.00% |
| SmolTalk (general chat) | 46,000 | 41,554 (90.33%) | 6,456 | 38,499 | 33,605 | 15.11% / 34.84% |

At 192, one of the MBPP rows and 85 TinyGSM rows retain zero supervised assistant tokens. At 384 every row in those two builds retains at least one. For the unfiltered Magicoder Python build, 33,823 rows (89.52%) have zero supervised targets at 192, and 10,938 (28.95%) still have zero at 384. Its catalog prompts are often long enough to consume the row before the answer. The standard audit build produced 37,784 train and 500 held-out rows with fingerprint `bd343186f6f0b3fc79b635a5477bd30f25e3c72a57829f75343e7dfcc6eb301d`. The original length and pretraining screens used the four-source SFT mixture. These are tokenization censuses. The actual mixture, ordering and packing determine the consumed dose.

The MBPP catalog formatter uses the same evaluation helper for the natural-language problem and one visible assert, which shows the function name and its call shape. The assistant target is fenced Python with an end-of-turn token. All 446 built training prompts reproduce the official template, as do all 91 validation prompts. The prior audit checked that the shown assert and the reference have a function name in common for all 446 training rows. TinyGSM instead uses the official Python Math prompt and a fixed `solution()` entry point. Magicoder copies the catalog problem and solution fields; function names and example tests depend on the row. Magicoder Code and Magicoder Broad are selected standard-pipeline builds from W6. Their observed cut rates are specific to those populations. The whole-catalog Python census includes 37,460 rows whose first assistant message has a fenced block. [Prompt and loader audit](../failure-analysis-d14/RESULTS.md) · [W6 source builds](../sft-code/RESULTS.md)

## Design

| Pair | Control | Intervention | Shared conditions |
|---|---|---|---|
| Fixed-parent SFT | Tail 192 × 512, microbatch 32 × 192 | Tail 384 × 256, microbatch 16 × 384 | Same archived W2 parent checkpoint within seed, same examples and LR schedule, 98,304 positions per update and 6,144 per microbatch |
| Fresh pretraining | FineWeb / FineMath / CodeParrot 20/40/40 | FineWeb / FineMath / CodeParrot 10/40/50 | Same W2 corpus builds, native four L40S ranks, d14, 4,737 updates, 512 × 1,024 positions per update, original warmdown 0.25, identical downstream recipe |

The fixed-parent contrast tests the larger recovery step from 192 to 384. W20 tested a smaller increase to 256 and complete-MBPP oversampling, and neither improved the primary overall score. The 384 arm recovers 97 of the 100 clipped MBPP rows and 196,328 of the 211,190 clipped TinyGSM rows before packing. The batch geometry also changes, so the result estimates the effect of the longer-context recipe as deployed, including exposure changes caused by packing. [W20 paired results](../sft-tail-interventions/RESULTS.md)

W20's MBPP dose increase and W28's complete-row parent rebalancing did not produce a material MBPP gain, even though most wrong outputs attempt the requested function. This motivates screening broader base-level Python exposure. The treatment transfers ten percentage points of nominal token fetch weight from FineWeb to CodeParrot. W24 measured 18.50% CodeParrot in W2's packed loss positions at a nominal 40% fetch weight, so the intervention's effective share depends on packing and repetition. W18's aggressive CodeParrot selection compared with historical W2. W37 holds corpus identity fixed and uses a freshly trained control, testing share rather than a code-selection rule. One base pair is a screen. SFT-seed uncertainty does not measure pretraining-seed variability. [W18](../pretrain-code-select/RESULTS.md) · [W24](../pretrain-data-budget/RESULTS.md) · [W28](../sft-parent-d14/RESULTS.md)

All new SFT runs use W27 strict deterministic mode with the cuBLAS workspace setting and math SDPA, on one L40S, with seeds 1, 2 and 42. The fresh bases use the same 1,416-update parent with the 2,220-update horizon, LR fraction 0.8 and mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. All tails use the 150-update horizon, stop at 100, and use LR fraction 0.4, fresh optimizer and `gsm8k:16,mbpp:8,tinygsm:0.125`. The evaluator is the pinned official greedy solver. The primary endpoint is the four-subset mean at tail 75. Tail 50 and 100 and validation-selected peaks are secondary. An MBPP improvement loses on the primary objective if larger combined declines in the other subsets reduce the overall mean. The collector verifies every scored lineage and reports all four subsets, paired item and seed intervals, and actual MBPP target exposure. [W27 calibration](../deterministic-training/RESULTS.md)

The CPU preflight derives the same per-lineage FLOPs from `estimate_flops()` for both pairs and checks the immutable W2 parent ledgers, official config, and catalog fingerprints. Every tail checkpoint is planned within the strict 3e18 cap.

| Stage | Cumulative lineage FLOPs |
|---|---:|
| Pretraining 4,737 | 2,830,116,177,932,451,840 |
| Parent 1,416 | 2,988,738,902,281,420,800 |
| Tail 50 | 2,994,339,987,180,748,800 |
| Tail 75 | 2,997,140,529,630,412,800 |
| Tail 100 | 2,999,941,072,080,076,800 |

## Kuma jobs and collection

Scratch root is `/scratch/bche/cs433-mbpp-lift-w37`. Training inputs come from the frozen standard-pipeline catalog builds and W2 parents. The validation suite and archived predictions are used only for evaluation and diagnosis.

| Slurm array | Tasks | Request and dependency |
|---|---|---|
| `5243588` | 0 rebuilds 20/40/40, 1 trains 10/40/50 | Four L40S ranks per task, 4 h 30 min limit |
| `5243589` | 0–2 tail control, 3–5 tail SL384 | One L40S per task, up to three concurrent, 30 min limit |
| `5243590` | 0–2 SFT on fresh 20/40/40, 3–5 SFT on fresh 10/40/50 | One L40S per task, up to three concurrent, 90 min limit, after both tasks of `5243588` succeed |

Seed order within each SFT block is 1, 2 and 42. All six fixed-parent tasks completed with exit code `0:0` in 5:01–6:00 each. Both four-rank bases and all six dependent SFT lineages completed. The startup logs verified the four-rank recipe and expected mixture for each base.

```sh
ssh kuma 'bash /scratch/bche/cs433-mbpp-lift-w37/runner/collect.sh'
```

The per-item taxonomy is in scratch `replay.jsonl`, with archive hashes in `diagnosis/archives.sha256`. The five reused or selected-source census rows are in `census.jsonl`, and the whole-catalog Python Magicoder row is in `magicoder-census.jsonl`. The local [CPU audit](audit.py) corresponds to the final deployed `diagnosis/audit-final.py`. Reproduce the taxonomy and the whole Magicoder audit with the pinned environment and [standard build runner](audit-magicoder.sh).

## Fixed-parent result

The 384-position tail on the original W2 parents improved MBPP Easy by 0.73 pp, from 4.40% to 5.13%, while losing 0.53 pp overall at the primary tail-75 endpoint. The paired overall intervals span zero. Arithmetic declined by 4.67 pp and GSM8K Easy by 1.36 pp, while Python Math gained 3.17 pp. The absolute per-seed MBPP target count rose from 70,872–73,442 to 75,954–78,314 at update 75. Its share fell from 1.89–1.95% to 1.74–1.79% because more non-MBPP targets fit too.

| Tail | Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall change | Paired item 95% CI | Paired seed 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 50 | 192 control | 37.82% | 49.83% | 34.01% | 62.67% | 4.76% | — | — | — |
| 50 | 384 | 36.16% | 41.67% | 33.79% | 65.17% | 4.03% | −1.66 pp | [−3.70, +0.44] | [−6.66, +3.35] |
| **75** | **192 control** | **39.59%** | **55.83%** | **35.15%** | **63.00%** | **4.40%** | — | — | — |
| **75** | **384** | **39.06%** | **51.17%** | **33.79%** | **66.17%** | **5.13%** | **−0.53 pp** | **[−2.57, +1.51]** | **[−7.30, +6.23]** |
| 100 | 192 control | 37.68% | 51.00% | 34.24% | 61.83% | 3.66% | — | — | — |
| 100 | 384 | 39.01% | 51.67% | 34.24% | 65.00% | 5.13% | +1.32 pp | [−0.61, +3.27] | [−4.00, +6.65] |

Validation selected tail 75 as the highest observed three-seed mean in each arm. The highest single checkpoint was 40.69%, from the 384-position seed-2 tail at update 100.

## Stacked-parent follow-up

W34 showed a +4.72 pp overall advantage at tail 25 with stacked parents on fresh SFT seeds 3, 4 and 5. The W37 follow-up uses the existing W28b stacked parents for seeds 1, 2 and 42, which use 256 positions and a 1,416-update LR horizon with the same position budget. Within each seed, both strict deterministic tails start from the same frozen stacked checkpoint, and the sole recipe change is 192 versus 384 tail positions at matched positions per update. The earlier 384 result motivates testing the modest MBPP gain on the stronger parent even though it lost overall at tail 75. The follow-up retains tail 75 as the primary endpoint. [W34 stacked SFT evidence](../reliability-gate/RESULTS.md)

Kuma accepted array `5244013` in fresh scratch root `/scratch/bche/cs433-mbpp-lift-w37-stacked`. The CPU preflight verified all three frozen stacked parent ledgers, the W28b evaluation receipts, and the parent SHA-256 checks. Tasks 0–2 are the 192-position stacked control and tasks 3–5 are the 384-position stacked arm, in seed order 1, 2 and 42 within each block. The collector verified all six completed lineages.

```sh
ssh kuma 'bash /scratch/bche/cs433-mbpp-lift-w37-stacked/runner/collect.sh'
```

## Stacked-tail and code-heavier pretraining results

All means use SFT seeds 1, 2 and 42 at the prespecified tail 75. In the stacked pair the longer tail gained 6.33 pp on Python Math and lost 1.83 pp on MBPP Easy. The code-heavier fresh base gained 0.73 pp on MBPP Easy and lost 0.29 pp overall.

| Comparison | Control overall | Candidate overall | Control → candidate MBPP Easy | Overall Δ (pp) | Paired item 95% CI (pp) | Paired SFT-seed 95% CI (pp) |
|---|---:|---:|---:|---:|---|---|
| Stacked parent, 192 → 384 tail | 40.70% | 39.96% | 6.23% → 4.40% | −0.74 | [−2.83, +1.35] | [−2.44, +0.95] |
| Fresh base, 20/40/40 → 10/40/50 | 33.12% | 32.83% | 2.56% → 3.30% | −0.29 | [−2.54, +1.97] | [−2.77, +2.19] |

Validation selected tail 75 for both stacked arms (40.70% and 39.96%), tail 50 for the fresh control (35.90%), and tail 100 for the code-heavier base (34.91%). The two collectors verified 54 scored lineages, with a maximum of **2,999,941,072,080,076,800 FLOPs**. The [Magicoder follow-up](magicoder512/RESULTS.md) adds 18 treatment evaluations and reuses the W38 stack512-short control.
