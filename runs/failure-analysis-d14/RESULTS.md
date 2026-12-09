# D14 failure analysis at tail update 75

**MBPP Easy mostly fails on implementation.** Of 259 failures, 99 are failed checks on executable code, 73 are runtime exceptions, and 68 are syntax or compile errors away from the suspected truncation boundary. The visible function interface accounts for 11 failures. The MBPP training and evaluation prompts use the same format, but the SFT loader cuts 94 of 446 training code bodies at 192 input positions and MBPP supplies only about 0.57% of supervised parent positions and 1.93% of tail positions. The strongest next tests are a complete-row MBPP dose, a 256-position tail at matched compute, and a targeted short GSM8K calculator mixture.

## Scope

Three archived official runs, `sft:t-s{1,2,42}:75`, from `/scratch/bche/cs433-sft-final-d14-9796ab9/results/t-s*-75.{predictions.jsonl,calls.json,json}`. Each archive joined one-to-one to all 638 IDs in `data/val/`. Math scores were independently recomputed with the official extraction and scorer. MBPP programs were rechecked on CPU using the official imports, tests and execution guard. Every MBPP pass/fail matched its archive. Report counts pool seed-item trials unless a denominator says otherwise. The same validation item appears once per seed. [Historical recipe and scores](../sft-final-d14/RESULTS.md)

| Subset | Seed 1 | Seed 2 | Seed 42 | Mean |
|---|---:|---:|---:|---:|
| Arithmetic | 113/200 | 111/200 | 107/200 | 55.17% |
| GSM8K Easy | 51/147 | 48/147 | 55/147 | 34.92% |
| Python Math | 129/200 | 122/200 | 127/200 | 63.00% |
| MBPP Easy | 5/91 | 4/91 | 5/91 | 5.13% |
| Official | 40.30% | 38.39% | 39.98% | **39.55%** |

Eleven of the 91 MBPP validation IDs passed under at least one of the three seeds. None passed under all three.

## MBPP Easy

| Primary result | Seed 1 | Seed 2 | Seed 42 | Pooled |
|---|---:|---:|---:|---:|
| Pass | 5 | 4 | 5 | 14 |
| Wrong logic, check failed | 38 | 25 | 36 | 99 |
| Runtime exception | 24 | 23 | 26 | 73 |
| Syntax or compile error | 18 | 30 | 20 | 68 |
| Likely incomplete at decode cap | 1 | 5 | 2 | 8 |
| Wrong signature | 5 | 3 | 1 | 9 |
| Wrong or missing function name | 0 | 1 | 1 | 2 |
| Empty, fence, or standalone prose causing failure | 0 | 0 | 0 | 0 |

Each failure gets one primary label. Code was parsed, compiled and scored with the official program builder. For failures that could be executed, the shown assert was run separately to identify where the error first appeared. Of 183 failures that compiled, 12 passed the shown assert and still failed the full tests. Seed 1 item 241 parses as an AST but fails compilation because the function has a duplicate parameter. The most common runtime errors were `TypeError` (40) and internal `NameError` (19).

The historical prediction stores the solver's extracted program. The official solver extracts the first fenced block, accepts an unterminated opening fence, and falls back to the whole response when there is no fence. The evaluator extracts again. Thus the raw frequency of missing fences or prose outside the returned code is unavailable from these files. The table counts observed scoring failures due to formatting, after extraction. It includes a separate cap label only where the first parse issue is near the end of the retained program and the metered decode reaches 512. Fifteen failures reached 512, including seven with an earlier syntax, name, or execution error. A cap hit can also coincide with emitting a terminal token on the last step. [Official solver](../../solvers/default.py), [Extraction and scoring](../../tasks/eval_suite.py), [Metering](../../nanochat/inference.py)

| Validation example | What the archived result shows |
|---|---|
| Seed 1, `mbpp_easy/258` | `count_odd(list1)` returns `list1.count(2)` on a task that asks for the number of odd elements. The shown assert fails. |
| Seed 1, `mbpp_easy/173` | The correct function name is declared, but `((x) for x in (x-1))` raises `NameError` when it evaluates the iterable. |
| Seed 1, `mbpp_easy/127` | The correct name and two arguments are present, but `if (x*y)%2==0):` has an unmatched parenthesis. The body also attempts parity where the prompt asks for multiplication. |
| Seed 1, `mbpp_easy/298` | The shown assert calls `intersection_nested_lists` with two arguments. The generated function requires a third. |
| Seed 42, `mbpp_easy/98` | The assert nests `multiply_num(...)` inside `math.isclose(...)`. The model defines `math_isclose`, leaving the requested function undefined. |
| Seed 2, `mbpp_easy/381` | The 512-step generation repeats indexed expressions and ends in an open list comprehension. |

### Exact MBPP prompt and target

The solver passes the stored `item["question"]` directly to `MeteredLM.render_chat`. It appends the assistant start token with an empty assistant prefix. For item 339, the decoded token stream is:

````text
<|bos|><|user_start|>Write a python function to find the maximum occuring divisor in an interval.
Your code should pass this test:
assert find_Divisor(2,2) == 2<|user_end|><|assistant_start|>
````

MBPP SFT calls the same `render_mbpp_question` with the description and first assert. The prefix matches structurally, including the exact instruction text. The assistant target adds fenced Python and an assistant-end token. Here is the first built training row at its full length of 271 rendered tokens:

````text
<|bos|><|user_start|>Write a function to find the index of the first occurrence of a given number in a sorted array.
Your code should pass this test:
assert find_first_occurrence([2, 5, 5, 5, 6, 6, 8, 9, 9, 9], 5) == 1<|user_end|><|assistant_start|>```python
def find_first_occurrence(A, x):
    (left, right) = (0, len(A) - 1)
    result = -1
    while left <= right:
        mid = (left + right) // 2
        if x == A[mid]:
            result = mid
            right = mid - 1
        elif x < A[mid]:
            right = mid - 1
        else:
            left = mid + 1
    return result
```<|assistant_end|>
````

The 193-token render ends in whitespace after `result = mid`. The remainder of the branch, return, closing fence, and assistant end are lost. All 446 built MBPP train rows had at least one function name shared by a top-level reference definition and a call in the shown assert. Validation prompt lengths were 33–290 tokens. There is no additional instruction at evaluation to copy the function name or use a code fence. [MBPP catalog formatter](../../tasks/mbpp.py), [Chat tokenizer](../../nanochat/tokenizer.py)

## Exact SFT cutoff census

Read the selected run's built `train.jsonl` sources through its `nanochat/data/sft/` symlinks using the run tokenizer, SHA-256 `38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459`. Counts are unique built rows before repetition, shuffle or packing. The SFT loader keeps `max_seq_len + 1` IDs to train the shifted target at the last position. It right-truncates before packing. Prompt text counts omit the wrapper markers. The assistant targets include the closing turn token but exclude tool outputs from loss. Code-body loss measures a missing suffix of the original fenced code, and GSM8K answer loss measures an incomplete or missing complete `#### number` segment. [Training loader](../../scripts/chat_sft.py), [Mask semantics](../../nanochat/tokenizer.py)

| Source | Train rows | Rendered length median / p90 / max | Prompt text cut at 192 | Prompt with wrapper cut at 192 | No supervised target left at 192 | Any target cut at 192 | Code body or final answer cut | Closing fence or answer marker missing |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| MBPP | 446 | 141 / 259 / 935 | 1 | 1 | 1 | 100 (22.42%) | 94 code bodies | 98 fences |
| TinyGSM | 300,000 | 227 / 342 / 1,563 | 74 | 84 | 85 | 211,190 (70.40%) | 203,229 code bodies | 209,171 fences |
| GSM8K | 7,100 | 166 / 263 / 492 | 1 | 1 | 1 | 2,420 (34.08%) | 2,387 answers | 2,307 markers |

The one MBPP prompt cut loses part of the appended assert and the entire assistant target. One MBPP and 93 TinyGSM rows have no code body left by the cutoff, including some TinyGSM rows whose target still starts with a fence. In GSM8K, 33 rows lose only the assistant end. Across GSM8K training, 3,460 of 22,554 tool-close tokens are beyond the cutoff, and 37 rows with calls lose every tool close. This demonstrates a supervision deficit even though all prior prompt text fits for 7,099 of the 7,100 rows.

| SFT positions | MBPP clipped / code body clipped | TinyGSM clipped / code body clipped | GSM8K clipped / final answer clipped | Supervised target tokens retained, MBPP / TinyGSM / GSM8K |
|---|---:|---:|---:|---|
| 192 | 100 / 94 | 211,190 / 203,229 | 2,420 / 2,387 | 83.03% / 67.26% / 83.96% |
| 256 | 46 / 41 | 102,823 / 97,517 | 809 / 790 | 93.11% / 86.35% / 95.60% |
| 384 | 3 / 3 | 14,862 / 13,929 | 43 / 39 | 97.97% / 98.14% / 99.85% |
| 512 | 2 / 2 | 1,977 / 1,863 | 0 / 0 | 98.68% / 99.71% / 100.00% |

The actual checkpoint counters show MBPP supplied 467,002–475,304 supervised positions out of roughly 81.8 million in the parent and 70,872–73,442 out of roughly 3.76 million in the tail. TinyGSM occupied about 69% of supervised parent positions and 30% of tail positions. These are consumed positions, including repetitions, and distinguish the observed dose from the nominal source weights. The formats are also different across tasks. TinyGSM explicitly requests the constant entry point `solution()`, while MBPP requires adapting to each description and assert.

## Arithmetic and the calculator

The sidecar counts a paired `<|python_start|>…<|python_end|>` span as an attempted call and an immediately adjacent output span as a returned call. The engine computes the expression chosen by the model and inserts the result. It does not check whether the expression represents the question or whether the final response uses the return. All 476 Arithmetic trials with a call had a return, and the other 124 had no markers. The table uses actual maximum operand digits, consistent here with the battery categories. Multiplication includes both 1×2-digit and 2×2-digit inputs, and compound items use three one-digit operands. [Captured span definitions](../sft-calculator/RESULTS.md), [Calculator engine](../../nanochat/engine.py)

| Operation | Max digits | Pooled trials | Correct with a call | Correct without a call | Overall correct |
|---|---:|---:|---:|---:|---:|
| Plus | 2 | 117 | 73/85 (85.9%) | 2/32 (6.3%) | 75/117 |
| Plus | 3 | 105 | 69/78 (88.5%) | 0/27 (0.0%) | 69/105 |
| Minus | 2 | 111 | 48/89 (53.9%) | 1/22 (4.5%) | 49/111 |
| Minus | 3 | 99 | 42/73 (57.5%) | 1/26 (3.8%) | 43/99 |
| Times | 2 | 129 | 81/116 (69.8%) | 1/13 (7.7%) | 82/129 |
| Compound | 1 | 39 | 12/35 (34.3%) | 1/4 (25.0%) | 13/39 |
| Total | | **600** | **325/476 (68.3%)** | **6/124 (4.8%)** | **331/600 (55.17%)** |

By seed, correct with a call was 111/163, 108/151 and 106/162. Without a call it was 2/37, 3/49 and 1/38. These are descriptive associations. Of 269 errors, 151 occurred despite a completed call and 118 occurred without one. On seed 1, `What is 90 times 37?` returned from two calls and the solver extracted `123210` for a reference of `3330`. On `What is 298 minus 787?`, a CPU replay matched the archived seed-1 answer and token count. The model called `298*787`, the calculator correctly returned `234526` for that expression, and the model labeled it as the subtraction result. The other two seeds returned `119` and `489` for the reference `-489`. The seed-1 replay of `709 minus 312` also matched its archive. The model switched to addition in prose, attempted the arithmetic without a call, and returned `101` for the reference `397`.

For subtraction with a negative reference, the model got **5/59 with a calculator return and 0/13 without one**. With a nonnegative reference it got **85/103 with a return and 2/35 without one**. The large gap conditional on a return prioritizes signed and operand-order examples over raising invocation alone.

The exact arithmetic user text is a short bare question, such as `What is 90 times 37?`, or a symbolic one such as `What is (6 * 4) * 9?`. After chat wrapping, validation Arithmetic prompts use 12–16 tokens. GSM8K train prompts are also wrapped as a bare user message, but typically tell a story with units and implicit operations. One built example asks how much bubble bath is required for 13 double rooms and 14 single rooms at 10 ml per guest. Its target uses three separate intermediate calls. The first is shown below, and the full completion ends with `#### 400<|assistant_end|>`.

```text
In the rooms for couples, there are 13 rooms * 2 people per room = <|python_start|>13*2<|python_end|><|output_start|>26<|output_end|>26 people.
```

GSM8K has 383 rows with one call, 2,059 with two, 4,567 with three or more, and 91 with zero. Of 22,554 expressions, 17,768 match a single binary operation on integer operands, including 6,847 multiplications, 4,135 additions and 3,641 subtractions. Just 178 expressions in the entire source contain parentheses and two or more operator characters in a numeric string, a broad proxy for the battery's compound expressions. Only 2,288 of the 2,442 one- or two-call rows fit at 192. There are 2,441 at 384. These examples teach computing intermediate quantities from prose. The battery often requires mapping a naked operation directly to the call and preserving the result as the final number.

| Catalog SFT source | Audited built train rows | Rows with executable calculator parts | Structured call count |
|---|---:|---:|---:|
| GSM8K | 7,100 | 7,009 | 22,554 |
| MBPP | 446 | 0 | 0 |
| TinyGSM | 300,000 | 0 | 0 |
| MetaMathQA | 233,209 | 0 | 0 |
| Magicoder | 613 broad and 543 code-filtered rows, separately built | 0 | 0 |
| SmolTalk | 46,000 baseline rows | 0 | 0 |

Only the GSM8K formatter emits structured `python` and `python_output` parts. MBPP, TinyGSM and Magicoder teach text containing code. MetaMathQA emits prose with a final numeric answer. The SmolTalk sample contains five assistant messages with literal `<<…=…>>` lookalikes, but its formatter yields strings and the tokenizer treats the markers as ordinary text rather than engine tokens. The zero structured counts also follow from the string-only formatters across the catalog. [GSM8K formatter](../../tasks/gsm8k.py), [SmolTalk formatter](../../tasks/smoltalk.py), [Catalog definitions](../../scripts/prepare_data.py)

## GSM8K Easy

| Archived outcome on incorrect trial | Seed 1 | Seed 2 | Seed 42 | Total |
|---|---:|---:|---:|---:|
| Reached 512 decode steps, regardless of tool use | 3 | 5 | 1 | 9 |
| Below cap, wrong extracted number, at least one returned call | 79 | 79 | 80 | 238 |
| Below cap, paired call with no returned span | 1 | 0 | 0 | 1 |
| Below cap, wrong extracted number, no tool markers | 13 | 15 | 11 | 39 |
| Returned no extractable number | 0 | 0 | 0 | 0 |
| Total failures | 96 | 99 | 92 | **287** |

The original evaluator retained a final number in all 441 trials, because `aggregate_math` applied the extractor before saving `#### <number>`. The extractor falls back from `####` to “answer is”, boxed values, and finally the last number anywhere in the response, including a tool return. The archive omits the raw completion, including the chosen tool expression and which extraction path fired. [Math extraction](../../tasks/eval_suite.py), [Math aggregation](../../solvers/default.py), [Output saved by the evaluator](../../scripts/evaluate.py)

At cap, six saved failures have very long repeated decimal tails and two additional saved failures return a short wrong number. The remaining case is the repeated-zero output for seed 1 item 1103. For example, seed 2 item 1018 asks how many minutes it takes to read 18 pages at 10 minutes per 3 pages. The archive ends with a long `3.333…` instead of 60. This is consistent with looping on the per-page intermediate. Even fixing every cap-hit failure would add at most 2.04 GSM8K percentage points, or 0.51 points overall, on these trials.

The full Jed CPU replay ran the official solver on all 287 archived failures with the same checkpoint files, tokenizer, prompt and decode limits. A trace qualified when the solver output, metered token count, marker presence, call count and return count all matched the historical record. Float32 matched 225/287. A bfloat16 retry on the 60 below-cap disagreements recovered 23 more, for 248/287 in total. Seven matched traces reached the cap. Of the 39 disagreements, two were already recorded at the cap and 37 remain unclassified below it. These checks establish consistency with the saved fields. The original raw texts were discarded, so token-for-token identity is unverified.

| Best supported primary diagnosis | Seed 1 | Seed 2 | Seed 42 | Total |
|---|---:|---:|---:|---:|
| Wrong reasoning or wrong expression in a matching below-cap trace | 77 | 77 | 81 | 235 |
| Arithmetic slip without a tool and a correct solution setup | 1 | 4 | 0 | 5 |
| Final-answer transcription or extraction as the primary error | 1 | 0 | 0 | 1 |
| Decode cap, from the archive | 3 | 5 | 1 | 9 |
| Below-cap cause unresolved after CPU replay | 14 | 13 | 10 | 37 |
| Total | **96** | **99** | **92** | **287** |

The reasoning category includes wrong operators, quantities, omitted steps and continuing with an unnecessary operation after calculating the sought value. In 185 matching below-cap failures, the last calculator return is numerically the wrong final answer, which locates the error at or before construction of that expression. Across the matching below-cap trials, 19 contain a calculator return numerically equal to the reference somewhere in the trace, including coincidental intermediate matches. All 241 matching below-cap traces contain a numeric `####` marker. Some wrong setups also have an arithmetic slip or dropped sign later, so the table counts only the primary mechanism. The five isolated no-tool slips are seed 1 item 958 and seed 2 items 197, 222, 884 and 1184.

The raw examples below are from archive-consistent seed-1 CPU generations.

| Validation item | Primary observed mechanism | Evidence from matching CPU replay |
|---|---|---|
| `gsm8k_easy/1106` | Wrong reasoning with a tool | The model multiplies 100 by 5 and divides by 4. It should divide by both quantities. Both calculator returns are correct for the requested expressions. |
| `gsm8k_easy/1080` | Wrong reasoning without a tool | The model treats one jellyfish per second as one per hour and ignores that five springs act at the same rate. |
| `gsm8k_easy/440` | Wrong reasoning plus unaided arithmetic slip | After converting 3 yards to 9 feet it substitutes area minus length for perimeter and states `360 - 9 = 291`. The invalid setup precedes the arithmetic error. |
| `gsm8k_easy/845` | Wrong reasoning plus unaided arithmetic slip | The model computes `20 - 5 - 8 = 3` without a tool and answers with its count for the intersection. The arithmetic should give 7, and the requested total also includes the 5 math-only students. |
| `gsm8k_easy/481` | Wrong reasoning plus unaided arithmetic slip | The model divides by the year 2010 rather than taking three quarters of 48. It also states `0.28 + 0.28 = 0.40` without a tool and returns `40`. |
| `gsm8k_easy/958` | Arithmetic slip without a tool | The model sets up `1.2x = 48` correctly and explicitly writes `48/1.2 = 260`. The quotient is 40. |
| `gsm8k_easy/873` | Final-answer transcription | Both calculator expressions and prose correctly give `12.0` dollars left. The model writes `#### 120` and the official extractor follows that explicit marker. |

Jed receipts `42607623` and `42608128` completed on the academic CPU partition, with 12 CPU cores requested and no GPU. The replay scripts and raw CPU outputs are in `/scratch/bche/w16-ctx7f89/`. These are validation diagnostics only. The replay used frozen model weights. Three temporary checkpoint copies remain under `/home/bche/.cs433-transfer/w16-ctx7f89/nanochat/chatsft_checkpoints/` because the SSH route denied subsequent cleanup connections.

## Ranked §8 interventions

The numerical targets below are prospective acceptance gates against the current three-seed control, with the other subset scores held constant for conversions to overall points. Past ablation results are measurements from their own base and schedule. This audit did not measure the accuracy gains of the proposed changes.

| Rank | Single change to evaluate | Expected effect and gain to test | Evidence and control |
|---:|---|---|---|
| 1 | **Increase the dose of complete MBPP examples.** Build an MBPP subset with the official formatter and require the whole assistant target to fit. At 192, 346 of 446 rows qualify. In a short low-LR tail, raise that subset from roughly 1.9% to an initial 4–6% of *consumed supervised positions*, matched on updates and compute. Monitor source counts and preserve enough GSM8K coverage. | Expect better executable-code rate first. Gate advancement on at least **+5 MBPP pp**, or **+1.25 overall pp** before changes on other subsets. Five extra passes per seed are about +5.5 MBPP pp. | The current MBPP source is small and most failures occur after the model has identified the entry point. A previous 8→32 plain repeat arm lost 0.73 MBPP pp on a different base. The distinction to test is greater exposure to intact reference programs, with full validation checks and syntax rate as the readouts. |
| 2 | **Use 256 SFT positions for a matched-compute tail.** Keep the parent fixed and compare 192 vs 256 before testing 384, with 512 reserved for a demonstrated long-target bottleneck. Hold positions/update at 98,304 using 384 sequences/update and 24 sequences/microbatch at 256. The corresponding 384 and 512 geometries are 256×384 / 16×384 and 192×512 / 12×512. Match cumulative FLOPs, schedule, source mix and seeds. | At 256, expect better terminal-answer and complete-code supervision. Gate on **+3 pp across MBPP and GSM8K combined**, or **+0.75 overall pp** with the other subsets unchanged, and require no overall regression. The direct measured benefit is 54 additional intact MBPP rows, 1,611 GSM8K rows and 108,367 TinyGSM rows. | A broad 384-position SFT arm on the earlier development base scored −4.64 overall pp and −0.36 MBPP pp. A 256 tail tests a smaller disturbance and captures most of the GSM8K target tokens. Record source-specific target counts and packing efficiency at each length. |
| 3 | **Reweight short, intact calculator traces in the GSM8K training source.** Start with a bounded dose of rows containing one or two structured calls, favoring intact subtraction, multiplication and signed or multi-operation expressions. Require a complete final answer and keep the ordinary GSM8K rows in the mixture. Select using only properties of the catalog training row and the existing formatter. | Expect more faithful expression construction and reuse of calculator results. Gate on **+5 Arithmetic pp** and no GSM8K regression, or **+1.25 overall pp** from Arithmetic alone. That requires 30 extra correct trials across three seeds, versus 151 existing Arithmetic failures that already returned a value. | The relevant gap is expression selection and final value as well as invocation. Compare accuracy by operation and by tool return, and capture raw traces for diagnostics. The historical blanket `fit192` filter scored −0.05 overall pp at its final checkpoint. A targeted subset with an unfiltered control tests a different hypothesis. |
| 4 | **Filter CodeParrot pretraining files toward short documented functions.** Keep original whole files and apply AST/length predicates such as a compileable module, a small number of top-level functions, and a docstring with a clear input/output contract. Use the standard pretraining pipeline and keep the CodeParrot token allocation and the SFT recipe fixed for the comparison. | Expect fewer syntax/runtime errors on code. Use **+5 MBPP pp** as the threshold to justify a full-base rerun, with a small rule-selection benchmark first. | The base uses a 40% CodeParrot pretraining mixture and most MBPP errors are code-synthesis errors. Broad Magicoder SFT supplied little MBPP improvement on historical controls. Filtering code files targets a different stage and expands the number of distinct suitable routines relative to repeating 446 SFT rows. |
| 5 | **Defer a broad MetaMathQA cut.** If runs later show that calculator behavior is diluted, compare modest matched-budget parent reallocation from MetaMathQA to GSM8K while retaining the successful tail. | Expected standalone overall gain is **uncertain and plausibly negative**. Require a positive paired overall change and no GSM8K regression to adopt it. | Its 233,209 built rows contribute no structured tool targets, but the winning tail already excludes MetaMathQA. Reducing it in the earlier experiment cost 3.60 overall pp and 9.97 GSM8K pp, with a shorter realized run. |

Build all selections from the permitted catalog training rows through the standard pipeline and retain the manifest and overlap checks. CodeParrot is pretraining-only. Keep the validation examples, predictions and diagnostic replays outside training. Keep the official tokenizer, solver, calculator and evaluator fixed. [Binding rules summary](../../README.md#8-rules-on-data-models-and-evaluation), [Earlier SFT ablations](../sft-ablation/RESULTS.md), [Earlier calculator experiments](../sft-calculator/RESULTS.md), [Earlier code experiments](../sft-code/RESULTS.md)

From 39.55%, 60% requires about 81.8 summed subset percentage points. An illustrative combination is Arithmetic 80%, GSM8K Easy 55%, Python Math 70% and MBPP Easy 35%. The proposed acceptance gates are smaller diagnostic advances. The measured error pools identify room for improvement but do not verify a path to 60%.

## MBPP item verdicts

Each ID below is in `mbpp_easy/`. Logic is a failed assertion. Runtime is a non-interface exception. Cap is likely incomplete code at the generation limit. † means the shown assert passed and the full evaluator failed.

| ID | Seed 1 | Seed 2 | Seed 42 |
|---:|---|---|---|
| 15 | Syntax | Logic | Syntax |
| 16 | Syntax | Logic | Logic |
| 37 | Runtime | Logic | Runtime |
| 40 | Runtime | Logic | Runtime |
| 41 | Pass | Pass | Syntax |
| 49 | Logic | Syntax | Runtime |
| 56 | Logic† | Syntax | Syntax |
| 57 | Syntax | Syntax | Logic |
| 58 | Syntax | Runtime | Runtime |
| 62 | Logic† | Syntax | Syntax |
| 66 | Logic | Syntax | Syntax |
| 70 | Logic | Logic | Runtime |
| 72 | Logic | Runtime | Logic† |
| 75 | Logic | Syntax | Logic |
| 87 | Runtime | Runtime | Pass |
| 93 | Cap | Syntax | Pass |
| 98 | Syntax | Syntax | Name |
| 101 | Runtime | Runtime | Runtime |
| 106 | Runtime | Logic | Runtime |
| 116 | Runtime | Logic | Logic |
| 127 | Syntax | Pass | Logic |
| 131 | Syntax | Syntax | Logic |
| 133 | Logic | Logic | Logic |
| 135 | Logic | Syntax | Logic |
| 138 | Logic† | Logic | Logic |
| 154 | Logic | Syntax | Syntax |
| 162 | Logic | Syntax | Logic |
| 166 | Logic | Syntax | Logic |
| 173 | Runtime | Logic | Logic |
| 197 | Runtime | Runtime | Runtime |
| 201 | Syntax | Logic | Syntax |
| 222 | Logic | Runtime | Runtime |
| 234 | Pass | Runtime | Pass |
| 240 | Runtime | Runtime | Logic |
| 241 | Syntax | Cap | Cap |
| 242 | Runtime | Logic | Syntax |
| 251 | Runtime | Runtime | Runtime |
| 253 | Runtime | Runtime | Runtime |
| 257 | Runtime | Runtime | Runtime |
| 258 | Logic | Pass | Logic |
| 262 | Runtime | Syntax | Runtime |
| 265 | Logic | Runtime | Logic |
| 270 | Logic | Runtime | Logic |
| 271 | Logic | Logic | Logic |
| 273 | Runtime | Syntax | Runtime |
| 281 | Logic† | Syntax | Runtime |
| 298 | Signature | Logic | Logic |
| 308 | Signature | Syntax | Signature |
| 310 | Pass | Pass | Runtime |
| 312 | Syntax | Syntax | Syntax |
| 328 | Signature | Runtime | Runtime |
| 330 | Syntax | Cap | Logic |
| 333 | Logic | Syntax | Logic |
| 339 | Syntax | Syntax | Syntax |
| 345 | Pass | Runtime | Logic |
| 356 | Logic | Runtime | Syntax |
| 366 | Runtime | Syntax | Runtime |
| 372 | Logic | Syntax | Runtime |
| 375 | Logic | Logic | Logic |
| 378 | Logic | Logic | Runtime |
| 381 | Runtime | Cap | Syntax |
| 397 | Signature | Syntax | Logic |
| 405 | Logic† | Runtime | Logic |
| 410 | Logic | Signature | Runtime |
| 414 | Logic† | Signature | Syntax |
| 415 | Runtime | Syntax | Syntax |
| 418 | Syntax | Logic | Logic |
| 420 | Logic | Logic | Cap |
| 422 | Logic | Logic | Logic |
| 426 | Logic | Syntax | Pass |
| 435 | Runtime | Logic† | Logic |
| 436 | Runtime | Logic | Logic |
| 437 | Syntax | Runtime | Syntax |
| 439 | Runtime | Runtime | Pass |
| 446 | Syntax | Name | Syntax |
| 453 | Syntax | Runtime | Logic |
| 456 | Runtime | Syntax | Logic |
| 457 | Logic | Syntax | Logic |
| 459 | Syntax | Syntax | Logic |
| 464 | Logic† | Logic† | Syntax |
| 465 | Logic | Cap | Runtime |
| 470 | Runtime | Runtime | Syntax |
| 472 | Logic | Runtime | Runtime |
| 474 | Signature | Signature | Syntax |
| 476 | Logic | Logic | Logic |
| 479 | Runtime† | Syntax | Runtime† |
| 484 | Logic | Cap | Runtime |
| 490 | Logic | Logic | Syntax |
| 495 | Syntax | Syntax | Logic |
| 496 | Logic | Runtime | Runtime |
| 499 | Pass | Logic | Logic |
