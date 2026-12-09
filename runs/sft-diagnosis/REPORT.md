# sl192 SFT failure diagnosis

On the 20/40/40 cooldown-0.25 development base, the seed-42 sl192 checkpoint scored **25.6371%** on the official 638-item validation suite. It passed 25/200 Arithmetic, 43/147 GSM8K Easy, 115/200 Python Math and 3/91 MBPP Easy. The base ledger records 9.968570500739236e17 FLOPs, and the 871 SFT updates add 6.625934757435802e16 FLOPs, for 1.0631163976482816e18 total.

Kuma job `5229371` recovered the raw completions of all 200 Arithmetic, 147 GSM8K Easy and 91 MBPP Easy validation items. [The capture script](raw.py) uses the official greedy 512-token solver, prompt rendering, batching and scorer. It retains the decoded text before math aggregation or code extraction. It runs the full suite to preserve the archived batch shapes. All 638 solver outputs matched the archived outputs byte for byte after decoding and aggregation. The two earlier submissions, `5229359` and `5229362`, exited before generation due to the Slurm script path and a return-value unpacking error, respectively.

## Calculator use and arithmetic failures

| Subset | Correct | Items with calculator marker | Complete calls | Calls with returned output | Items with malformed markers | Items with a return equal to the reference | At generation cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arithmetic | 25/200 | 42 | 200 | 200 | 1 | 42 | 24 |
| GSM8K Easy | 43/147 | 14 | 35 | 35 | 0 | 3 | 2 |
| MBPP Easy | 3/91 | 0 | 0 | 0 | 0 | — | 8 |

On Arithmetic, 41/42 tool-using completions executed the expression parsed directly from the question. All 42 produced the correct numerical result at least once. Only 16/42 gave the correct answer after the solver extracted the final number. Among the 175 failures, **149** emitted no calculator markers, **20** produced the correct value and then supplied the wrong output from a later expression, and **6** had a correct tool value that did not survive later text, formatting or truncation. No tool-using Arithmetic failure lacked a correct calculator return. Of the 26 tool-using failures, 25 attempted more than one complete call and five reached the cap. The one malformed sequence reached the cap with its last call open.

- `arithmetic/2dm-1411` wrote `37 * 90 = 630` and ended with `#### 630`. The reference is 3330 and the completion never invokes the tool.
- `arithmetic/2ds-1057` correctly evaluated `7-43` to −36, then invoked the calculator on `7` and ended with `#### 7`.
- `arithmetic/2da-620` repeatedly evaluated `67+58` to 125, then reached the cap partway through another call. The official scorer extracted 67.

All three GSM8K Easy completions with a reference-valued return answered correctly. In a manual review of the 14 tool-using rows, those three completed the intended calculation chain. Four of the other eleven started with a usable intermediate and then applied the wrong operation. For example, `gsm8k_easy/334` added 24 paintball guns correctly, then divided by three when the problem called for four shares. `gsm8k_easy/653` computed the given weekly wage minus the initial account balance, while the needed first operation was the change in balance. Tool availability and tool expression choice contribute separately to the outcome.

## MBPP Easy failures

| Outcome | Count | Example |
|---|---:|---|
| Passed the official tests | 3 | `mbpp_easy/499` returns the circle diameter |
| Syntax error below generation cap | 20 | `mbpp_easy/339` leaves parentheses unmatched before its closing code fence |
| Reached cap with incomplete code | 8 | `mbpp_easy/456` repeats a list expression to token 512 with open brackets and an open code fence |
| Wrong or missing entry point | 3 | `mbpp_easy/49` defines `result` instead of `specified_element` and raises `NameError` |
| Logic error observed as an assertion failure | 27 | `mbpp_easy/127` multiplies each input by ten before multiplying them together |
| Other runtime exception | 30 | `mbpp_easy/37` calls `.split()` on a list |

The categories are exclusive. They use the candidate and test harness assembled by the official scorer. The 30 other runtime errors comprised 18 `TypeError`, six `NameError` for names other than the requested entry point, two `AttributeError`, two `RecursionError`, one `IndexError` and one `KeyError`. All eight capped outputs have incomplete syntax. Overall, 63/91 candidates compiled. MBPP already uses the same instruction layout in training and evaluation, and most failures extend beyond function naming or truncation.

## What the training loader presents to the model

[The data audit](data_audit.py) reads the exact built catalog manifests and first 50% of the shuffled MetaMathQA train file selected by sl192. It enumerates distinct selected rows per source before applying integer repeat factors. The loader renders at most **193 tokens** for a 192-position row, including the extra target token. For context 384 or 512 the corresponding caps are 385 or 513. Counts measure cropping by the renderer before best-fit packing.

| Source | Distinct rows selected | Passes over selected rows | Cut at 192 | Cut at 384 | Cut at 512 | Tool-call rows | Rows losing ≥1 tool call at 192 | Assistant targets retained at 192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 7,100 | 4 | 2,420 (34.08%) | 43 (0.61%) | 0 | 7,009 | 1,826 | 83.96% |
| MBPP | 446 | 8 | 100 (22.42%) | 3 (0.67%) | 2 (0.45%) | 0 | 0 | 83.03% |
| TinyGSM | 300,000 | 1 | 211,190 (70.40%) | 14,862 (4.95%) | 1,977 (0.66%) | 0 | 0 | 67.26% |
| MetaMathQA | 116,604 | 1 | 64,959 (55.71%) | 7,310 (6.27%) | 836 (0.72%) | 0 | 0 | 67.63% |

The cut removes every supervised assistant token in 1 GSM8K, 1 MBPP, 85 TinyGSM and 46 MetaMathQA examples. With repeats included, the planned 448,572-row mixture contains **50,280,623** assistant-mask targets before packing. TinyGSM contributes 69.22%, MetaMathQA 25.26%, GSM8K 4.95%, and MBPP 0.57%. Those are shares of the selected rendered rows. The loader's buffer and final microbatch affect the exact rows consumed in the last update.

The first GSM8K row trains the calculations `13*2`, `26+14`, and `40*10`. At its full 200 rendered tokens it ends in `#### 400<|assistant_end|>`. The 193-token render ends in a single `#` after the final tool's returned value. The first MBPP row uses the instruction “Write a function to find the index of the first occurrence of a given number in a sorted array,” followed by “Your code should pass this test:” and one assertion with the expected function name. Its 271-token conversation provides a fenced binary-search implementation. At the 193-token cutoff, the answer stops after `result = mid` and omits the rest of the function and the closing fence. The official MBPP prompt uses the same layout and shows one assertion, with different held-out problems and full tests.

Context 384 tests whether retaining complete GSM8K tool use, final answers and MBPP code improves official accuracy. Reducing MetaMathQA tests whether changing the balance of prose and tool-supervised math helps. Increasing MBPP repeats tests exposure to directly relevant Python instructions. Doubling all source passes tests additional training on the same proportions. The interpretations depend on the measured ablation results. [Ablation results](../sft-ablation/RESULTS.md)

The raw file, per-item diagnostic audit, source counts and job logs are under `/scratch/bche/cs433-sft-diagnosis-9796ab9/runner/` on Kuma. Validation text, completions and tests were used for diagnostics only.
