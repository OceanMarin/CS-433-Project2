# CS-433 fixed-SFT validation failure audit

The strongest archived team runs, `sl192` and `sl192_s123`, scored **26.0221% and 24.7721%**. Both scored **0/91 on MBPP Easy**, while scoring **131/200 and 114/200 on Python Math**. The strongest fixed-147-step runs inspected scored **11.7051%** and **11.6993%**. For both, nearly every math response yielded a number, and most incorrect code responses reached the official tests with compilable Python.

## Scope and receipts

The audit joins each archive to the same 638 released validation IDs and reproduces its recorded subset accuracies and official score. The official score gives the four subsets equal weight. The two highest completed fixed-147-step scores at inspection were the 20/40/40 cooldown-0.25 run (training task `5225395_1`, completed evaluation `5225927_1`) and the 60/40/0 matrix-LR-0.01 run (`5225628_0`). The seed pairs use `5184157_147`, `5225114_0`, `5225635_0`, and `5225635_1`.

The original course baseline receipt (`sft:d12_baseline`, 2,520 pretraining and 84 SFT steps) scored **7.8605%**. Its archive has a summary and checkpoint metadata only. The archived 638-item **coarse allocation replay** at the same step split scored **6.8257%** and supplies the baseline failure counts below. The 100/0/0 fixed-147-step arms are the matched controls. [Prediction paths and SHA-256 hashes](counts.json)

| Archive | Official score | Correct rows | Indeterminate failures / all failures | At generation cap / failed at cap |
|---|---:|---:|---:|---:|
| 20/40/40 cooldown 0.25 | 11.7051% | 88/638 | 544/550 | 16/16 |
| 60/40/0 matrix LR 0.01 | 11.6993% | 84/638 | 523/554 | 45/45 |
| 60/40/0 seed 42 | 11.3402% | 87/638 | 529/551 | 33/33 |
| 60/40/0 seed 123 | 11.2095% | 79/638 | 540/559 | 18/18 |
| FineWeb seed 42 | 9.6600% | 72/638 | 527/566 | 65/65 |
| FineWeb seed 123 | 8.0408% | 60/638 | 536/578 | 71/71 |
| Course-allocation replay | 6.8257% | 51/638 | 540/587 | 154/152 |
| Teammate sl192 (42) | 26.0221% | 197/638 | 396/441 | Unavailable |
| Teammate sl192 (123) | 24.7721% | 187/638 | 399/451 | Unavailable |

## What the archive can identify

- The official solver takes one greedy sample with at most 512 generation tokens. It extracts a number using `####`, “answer is”, and boxed markers in that order, then falls back to the last numeral. When it finds a number, it replaces the completion with `#### <value>` before the evaluator saves the output. The evaluator tests numeric agreement at relative tolerance `1e-6` with a scale floor of 1. The saved number confirms the scored mismatch, while the original reasoning and extraction context are usually unavailable.
- The solver selects the first fenced Python block, the remainder of an unterminated block, or the whole completion. The scorer applies extraction again and runs the imports, candidate, and full tests with a 20-second timeout and a 2 GiB memory cap. The saved result is Boolean. “Parseable” here means the assembled program parses with Python 3.10 grammar and compiles locally. “Parseable failed” can include assertion failures, runtime errors, missing entry points, and resource limits. An absent top-level declaration is an overlapping static clue because Python can also bind names dynamically. This audit executed no candidate code or tests.
- For the seven Kuma archives with the verified common tokenizer, reconstructed chat prompt length was subtracted from the recorded token meter. A cap hit means metered generation equaled the minimum of 512, remaining context, and remaining token allowance. The final slot can contain a stop token. The exact number cut off mid-generation remains indeterminate because the archive omits the finish reason. There were **402 cap hits, including 400 failures**, and **31 code outputs** combined a cap hit with incomplete syntax. The teammate tokenizer was unreadable, so teammate cap rates remain unavailable. All nine archives had zero inference-allowance violations.
- The indeterminate count includes wrong-number failures with unknown underlying generation errors and compilable code failures with unknown sandbox causes. It totals **4,534 of 4,837 failed run–item records**. Manual sample observations supplement these receipt-only counts. There were **zero blank solver outputs and zero empty extracted programs** over 5,742 run–item records. Two nonempty math outputs yielded no number.

[Default solver](../../solvers/default.py) · [Suite scorer](../../tasks/eval_suite.py) · [Evaluator](../../scripts/evaluate.py) · [Token metering](../../nanochat/inference.py) · [Execution wrapper](../../nanochat/execution.py)

## Math diagnostics

Counts use the listed subset denominator. The wrong-number column is also the receipt-only indeterminate count.

| Archive | Subset | n | Correct | Parseable number | Wrong number | No number | At cap |
|---|---|---:|---:|---:|---:|---:|---:|
| 20/40/40 cooldown 0.25 | arithmetic | 200 | 8 | 200 | 192 | 0 | 5 |
| 20/40/40 cooldown 0.25 | gsm8k_easy | 147 | 9 | 146 | 137 | 1 | 5 |
| 60/40/0 matrix LR 0.01 | arithmetic | 200 | 5 | 200 | 195 | 0 | 16 |
| 60/40/0 matrix LR 0.01 | gsm8k_easy | 147 | 10 | 147 | 137 | 0 | 10 |
| 60/40/0 seed 42 | arithmetic | 200 | 9 | 200 | 191 | 0 | 22 |
| 60/40/0 seed 42 | gsm8k_easy | 147 | 7 | 147 | 140 | 0 | 4 |
| 60/40/0 seed 123 | arithmetic | 200 | 1 | 200 | 199 | 0 | 10 |
| 60/40/0 seed 123 | gsm8k_easy | 147 | 13 | 147 | 134 | 0 | 2 |
| FineWeb seed 42 | arithmetic | 200 | 3 | 200 | 197 | 0 | 36 |
| FineWeb seed 42 | gsm8k_easy | 147 | 8 | 147 | 139 | 0 | 7 |
| FineWeb seed 123 | arithmetic | 200 | 2 | 199 | 197 | 1 | 42 |
| FineWeb seed 123 | gsm8k_easy | 147 | 12 | 147 | 135 | 0 | 10 |
| Course-allocation replay | arithmetic | 200 | 5 | 200 | 195 | 0 | 88 |
| Course-allocation replay | gsm8k_easy | 147 | 10 | 147 | 137 | 0 | 16 |
| Teammate sl192 (42) | arithmetic | 200 | 35 | 200 | 165 | 0 | Unavailable |
| Teammate sl192 (42) | gsm8k_easy | 147 | 31 | 147 | 116 | 0 | Unavailable |
| Teammate sl192 (123) | arithmetic | 200 | 42 | 200 | 158 | 0 | Unavailable |
| Teammate sl192 (123) | gsm8k_easy | 147 | 31 | 147 | 116 | 0 | Unavailable |

## Python diagnostics

“Parseable failed” is the receipt-only indeterminate count. “Missing def” counts those failures without a top-level declaration of the requested function.

| Archive | Subset | n | Correct | Parseable Python | Parseable failed | Invalid Python | Missing def | At cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20/40/40 cooldown 0.25 | python_math | 200 | 69 | 199 | 130 | 1 | 0 | 3 |
| 20/40/40 cooldown 0.25 | mbpp_easy | 91 | 2 | 87 | 85 | 4 | 3 | 3 |
| 60/40/0 matrix LR 0.01 | python_math | 200 | 64 | 192 | 128 | 8 | 0 | 16 |
| 60/40/0 matrix LR 0.01 | mbpp_easy | 91 | 5 | 68 | 63 | 23 | 2 | 3 |
| 60/40/0 seed 42 | python_math | 200 | 70 | 199 | 129 | 1 | 0 | 5 |
| 60/40/0 seed 42 | mbpp_easy | 91 | 1 | 70 | 69 | 21 | 0 | 2 |
| 60/40/0 seed 123 | python_math | 200 | 60 | 195 | 135 | 5 | 0 | 5 |
| 60/40/0 seed 123 | mbpp_easy | 91 | 5 | 77 | 72 | 14 | 1 | 1 |
| FineWeb seed 42 | python_math | 200 | 59 | 191 | 132 | 9 | 0 | 12 |
| FineWeb seed 42 | mbpp_easy | 91 | 2 | 61 | 59 | 30 | 3 | 10 |
| FineWeb seed 123 | python_math | 200 | 46 | 188 | 142 | 12 | 0 | 12 |
| FineWeb seed 123 | mbpp_easy | 91 | 0 | 62 | 62 | 29 | 1 | 7 |
| Course-allocation replay | python_math | 200 | 36 | 178 | 142 | 22 | 0 | 37 |
| Course-allocation replay | mbpp_easy | 91 | 0 | 66 | 66 | 25 | 1 | 13 |
| Teammate sl192 (42) | python_math | 200 | 131 | 199 | 68 | 1 | 0 | Unavailable |
| Teammate sl192 (42) | mbpp_easy | 91 | 0 | 47 | 47 | 44 | 4 | Unavailable |
| Teammate sl192 (123) | python_math | 200 | 114 | 191 | 77 | 9 | 0 | Unavailable |
| Teammate sl192 (123) | mbpp_easy | 91 | 0 | 48 | 48 | 43 | 2 | Unavailable |

In the matched seed pairs, FineMath reduced cap hits from **65 to 33** and **71 to 18**, while Python Math passes rose from **59 to 70** and **46 to 60**. Numeric extraction was already near saturation in the two controls.

## Stratified sample review

These twelve illustrative rows cover the four subsets, cap status, extraction, syntax, and callable presence. The fully enumerated counts above give prevalence.

| Run and item ID | Observation and limit |
|---|---|
| Cooldown · `arithmetic/2ds-1487` | A wrong normalized number below the cap. The reasoning and original number-selection context are absent. |
| Matrix LR · `gsm8k_easy/222` | A wrong normalized repeating decimal at the cap. The receipt cannot show whether later decoding would have changed the number. |
| FineWeb 123 · `arithmetic/1dc-1483` | Repetitive prose with no numeral at the cap. |
| Cooldown · `gsm8k_easy/1127` | Repetitive prose with no numeric answer at the cap. |
| Cooldown · `python_math/RIj6frRzpKcG2aGs` | Whitespace splits an identifier below the cap, creating invalid syntax. |
| Matrix LR · `python_math/smjqv5PrRHuGja3W` | An open docstring followed by repeated whitespace reaches the cap. The Python is visibly incomplete. |
| Matrix LR · `python_math/RtQ1OT6G2uG8Qm6u` | Compilable solution uses addition where the inverse operation is needed. |
| FineMath 123 · `python_math/RbW1OkX4eKtkZFTM` | Compilable solution uses an unrelated multiplication in the return-value computation. |
| Cooldown · `mbpp_easy/93` | The cap is reached, and the function signature already has invalid literal parameters. |
| Teammate `sl192` · `mbpp_easy/436` | Compilable candidate declares a differently named function. The receipt omits the first runtime failure. |
| Teammate `sl192_s123` · `mbpp_easy/366` | The named function exists and refers to an unbound name. The receipt omits the observed exception. |
| Teammate `sl192` · `mbpp_easy/258` | Unexpected indentation gives a definite syntax failure. Cap status is unavailable. |

## Teammate runner compatibility

The team repository `OceanMarin/CS-433-Project2` at main commit `9796ab994331a7eabc27792091aedb5c76e2dd2d` contains `sft_run.slurm`, `analyze.py`, `my_filters.py`, and the four `sl192*.json*` artifacts. The commit identifies the two SFT seeds as 42 and 123. The evaluator, default solver, inference wrapper, and suite scorer have the same Git blob IDs as the course versions in this workspace. The published runner is byte-identical to `/work/cs-433/team_test/mollagno/repo/sft_run.slurm`. Its work tree also contains `configs/data/sft_study.json` and `configs/data/sft_filtered.json` with catalog sources and selection filters. The teammate's `analyze.py` labels allowance violations as truncation and reads format markers from already normalized output.

Kuma jobs **5217623** and **5217803** completed with exit code 0. The submitted tags were `sl192` and `sl192_s123`, both with `gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`. These values specify source repetitions and a fractional MetaMathQA partition. Actual packed token shares were unavailable. The published runner defaults to `bche_pre2394:2394` on one L40S, disables optimizer warm-start, and allows iteration overrides. Its SFT entry point can stop on dataset exhaustion. The teammate archives record **9.712966128925409e17** pretraining and **6.625934757435802e16** SFT FLOPs, compared with **5.964102008989286e16** SFT FLOPs for the fixed-147-step diagnostic.

The runner declares model and result paths in `/scratch/mollagno/nanochat/chatsft_checkpoints/<EXP>` and `/scratch/mollagno/nanochat/results/<EXP>{.json,_outputs.jsonl}`. Access to that scratch tree was denied. Effective checkpoint arguments, exact update count, tokenizer hash, data manifests, and seed-123 implementation remain unverified. The archive supports comparison under the same official scoring configuration. A controlled training comparison would also need a matched base, tokenizer, optimizer policy, batch and steps, seed handling, and input manifests. The runner evaluates on one process and the fixed-147-step runs use four ranks. The evaluator documents sensitivity to batching near numerical ties.

## Recommendation

First recover the exact **`sl192`** recipe and reproduce it from the owner’s checkpoint metadata, tokenizer, manifests, and seed setup. It is the leading archived candidate in both reported seeds. Its gains span arithmetic, GSM8K Easy, and Python Math, while MBPP remains at zero. The recipe differences prevent attribution of the gain to MetaMathQA alone.

Then compare the recovered recipe with a **size-matched short-solution MBPP variant** using the teammate’s existing catalog selection filter. The submitted mixture already includes MBPP at repetition weight 8. Log the actual packed examples and loss-bearing token shares, hold the base, tokenizer, optimizer policy, update count and other source exposure fixed, and measure callable presence, compilability and sandbox pass rate on an independent catalog holdout. Track math and Python Math retention in that comparison. Keep official validation for diagnosis and exclude its items, tests, answers, and saved outputs from training. This audit launched no GPU jobs and uploaded no files.
