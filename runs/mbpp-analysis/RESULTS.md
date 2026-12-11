# W60 MBPP catalog train-split failure analysis

**Verdict: on the 374-problem catalog MBPP `train` split (`task_id` 601–974, zero validation overlap), the submitted `w59-split2-t50-r01` soup passes 259/374 (69.25%), beating both ingredients (`tail1` 64.17%, `tail2` 63.90%, +5.21 pp over ingredient mean) by cutting token-limit truncations (33.0 → 23), syntax/indentation errors (15.5 → 7), and runtime exceptions (33.5 → 27).** However, splitting the 374 items by SFT exposure explains the 4.40% (`4/91`) MBPP Easy validation score: `soup` passes **257/349 (73.64%)** of problems seen in `sft/mbpp/train.jsonl`, but only **2/25 (8.00%)** of the held-out `sft/mbpp/val.jsonl` catalog problems (`best_single` `w38-stack512-short` s42 t100 shows the same gap: **314/349 = 89.97%** seen vs **2/25 = 8.00%** unseen). Across `soup`'s 115 failures, **wrong logic (54, 47.0%)**, **runtime exceptions (27, 23.5%)**, and **token-limit truncation (23, 20.0%)** account for 90.4% of all failures, while **wrong logic + runtime exceptions** account for **87.0% (20/23)** of unseen-item failures.

## 1. Setup, models, and dataset integrity

All four checkpoints were verified by SHA-256 and evaluated on the 374 problems of `google-research-datasets/mbpp` (`subset="full"`, `split="train"`, `task_id` 601–974) using the official `solvers/default.py` solver (`OFFICIAL_CONFIG`: `num_samples=1`, `temperature=0.0`, `max_new_tokens=512`, `code_selection="first"`, `batch_size=256`) and official `tasks/eval_suite.py` + `nanochat/execution.py` sandbox (`20s` timeout, `2 GiB` memory cap).

- **Dataset check:** `0` overlap with `data/val/code_val.jsonl` (validation items were never inspected or used for diagnosis). `373/374` catalog reference solutions pass `build_program(item, code, tests)` directly; `task_id=927` (`max_height`) fails upstream because `test_setup_code` instantiates `Node(...)` before `build_program` appends the candidate `class Node` definition.
- **Evaluated models (Kuma job `5272890`, 1× L40S, `00:04:45`, exit `0:0`):**
  - `soup` (`w59-split2-t50-r01`): `/scratch/bche/results/submission/w59-split2-t50-r01/policy/model_000000.pt` (`76b6c0d543090114a824473a2f3e85a8810d88480299d53972486e324e1a1fd6`, 52.49% val)
  - `tail1` (ingredient 1, seed `52133`): `/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/nanochat/chatsft_checkpoints/split2-t50-tail-1-s52133/model_000050.pt` (`faaf3f37d38b68954074157054cfdf0ba3cf3832a3a6f8755b0cfeb98d6a3fc1`)
  - `tail2` (ingredient 2, seed `52134`): `/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/nanochat/chatsft_checkpoints/split2-t50-tail-2-s52134/model_000050.pt` (`455b3b6926993aa6f462869e5126d084954748b5176f8a4fffa4f336dc1e086c`)
  - `best_single` (`w38-stack512-short` s42 t100): `/scratch/bche/results/submission/w38-stack512-short-s123-s42-t100/policy/model_000100.pt` (`efc58a61446bab9ae5d5f4cb5cfc4866c0730c30b38665ac8b1c8a5b6b5a832b`, 48.60% val)

## 2. Failure counts across models (374 catalog MBPP `train` items)

| Model | Overall Pass | Seen (`sft/mbpp/train`, n=349) | Unseen (`sft/mbpp/val`, n=25) | Total Fail | Truncation at token limit | Formatting rejected | Syntax or indentation | Wrong name or signature | Missing return | Runtime exception | Wrong logic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `soup` | **259/374 (69.25%)** | 257/349 (73.64%) | 2/25 (8.00%) | 115 | 23 (20.0%) | 0 (0.0%) | 7 (6.1%) | 3 (2.6%) | 1 (0.9%) | 27 (23.5%) | 54 (47.0%) |
| `tail1` | 240/374 (64.17%) | 237/349 (67.91%) | 3/25 (12.00%) | 134 | 47 (35.1%) | 0 (0.0%) | 13 (9.7%) | 4 (3.0%) | 0 (0.0%) | 35 (26.1%) | 35 (26.1%) |
| `tail2` | 239/374 (63.90%) | 236/349 (67.62%) | 3/25 (12.00%) | 135 | 19 (14.1%) | 0 (0.0%) | 18 (13.3%) | 6 (4.4%) | 0 (0.0%) | 32 (23.7%) | 60 (44.4%) |
| `best_single` | 316/374 (84.49%) | 314/349 (89.97%) | 2/25 (8.00%) | 58 | 14 (24.1%) | 0 (0.0%) | 14 (24.1%) | 3 (5.2%) | 0 (0.0%) | 10 (17.2%) | 17 (29.3%) |

- **Secondary diagnostics:**
  - `soup` passes the shown `visible_tests[0]` on `261/374` (`259` full pass, `2` fail hidden tests); hits the 512-token limit on `24/374` (`23` failures + `1` pass on `mbpp_train/722` where the closed code block preceded trailing tokens); runtime exceptions are `TypeError` (10), `IndexError` (8), `NameError` (3), `Timeout` (2), `AttributeError` (2), `ValueError` (1), plus 1 other.
  - On the **25 unseen catalog items**, `soup`'s 23 failures are: **13 wrong logic (56.5%)**, **7 runtime exceptions (30.4%)**, **2 wrong name/signature (8.7%)**, and **1 syntax error (4.3%)**.

## 3. Failure categories and examples for submitted `soup` (`w59-split2-t50-r01`)

### Truncation at the token limit (23/374; 20.0% of failures)
- **`mbpp_train/633`** (`pair_OR_Sum`): generated `512/512` tokens (`AssertionError`). Code: `def pair_OR_Sum(arr,n) : |     ans = 0 |     for i in range(n) : |         for j in range(i + 1,n) :`
- **`mbpp_train/634`** (`even_Power_Sum`): generated `512/512` tokens (`SyntaxError: '(' was never closed`). Code: `def even_Power_Sum(n): |     sum = 0; |     for i in range(1,n + 1): |         sum = sum + (i*i*i*i*i*i*i*i*i*i...`
- **`mbpp_train/655`** (`fifth_Power_Sum`): generated `512/512` tokens (`AssertionError`). Code: `def fifth_Power_Sum(n): |     sm = 0 |     for i in range(1,n + 1): |         sm = sm + (i * i * 5)`

### Formatting the harness rejects (0/374; 0.0% of failures)
- None observed (`0` empty extractions or unstripped prose failures; all 374 outputs yielded Python extracted cleanly by `extract_program`).

### Syntax or indentation error (7/374; 6.1% of failures)
- **`mbpp_train/605`** (`prime_num`): `SyntaxError: invalid syntax (line 6)`. Code: `def prime_num(num): |   if num >=1: |                 return False |   else:`
- **`mbpp_train/630`** (`get_coordinates`): `IndentationError: unexpected indent (line 7)`. Code: `def adjac(ele, sub = []): |   if not ele: |      yield sub |   else:`
- **`mbpp_train/691`** (`group_element`): `SyntaxError: unmatched ')' (line 4)`. Code: `from itertools import groupby | def group_element(test_list): |   res = dict() |   for key, val in groupby(sorted(test_list), key = lambd...`

### Wrong function name or signature (3/374; 2.6% of failures)
- **`mbpp_train/769`** (`Diff`): missing `entry_point` `'Diff'` (defined `['diff']`). Code: `def diff(list1,list2): |     diff = list1 - list2 |     return diff`
- **`mbpp_train/925`** (`mutiple_tuple`): `TypeError: mutiple_tuple() missing 1 required positional argument: 'num2'`. Code: `def mutiple_tuple(num1, num2): |     mutiple = num1 * num2 |     return mutiple`
- **`mbpp_train/926`** (`rencontres_number`): missing `entry_point` `'rencontres_number'` (defined `['binomial_coeff']`). Code: `def binomial_coeff(n, k): | 	if (k == 0 or k == n): | 		return 1 | 	if (k == 1):`

### Missing return (1/374; 0.9% of failures)
- **`mbpp_train/755`** (`second_smallest`): no non-`None` return statement (`AssertionError`). Code: `def second_smallest(numbers): |   if (len(numbers)<2): |     return |   if (numbers[0] == numbers[1]):`

### Runtime exception (27/374; 23.5% of failures)
- **`mbpp_train/601`** (`max_chain_length`): `TypeError: '>' not supported between instances of 'Pair' and 'Pair'`. Code: `class Pair(object): | 	def __init__(self, a, b): | 		self.a = a | 		self.b = b`
- **`mbpp_train/620`** (`largest_subset`): `IndexError: list index out of range`. Code: `def largest_subset(list1, m): |     return set(list1[m])`
- **`mbpp_train/621`** (`increment_numerics`): `ValueError: invalid literal for int() with base 10: 'MSM'`. Code: `def increment_numerics(test_list, K): |   res = [str(int(ele) + K) for ele in test_list] |   return res`

### Wrong logic (54/374; 47.0% of failures)
- **`mbpp_train/603`** (`get_ludic`): `AssertionError`. Code: `def get_ludic(n): | 	ludics = [] | 	for i in range(1, n + 1): | 		ludics.append(i)`
- **`mbpp_train/608`** (`bell_Number`): `AssertionError`. Code: `def bell_Number(n): |     bell = [[0 for i in range(n+1)] |     for j in range(n+1)] |     for i in range(0, n+1):`
- **`mbpp_train/610`** (`remove_kth_element`): `AssertionError`. Code: `def remove_kth_element(list1, L): |     return list1[:L-1]`

## 4. Does souping change the error mix? (`tail1`, `tail2`, `soup`, `best_single`)

| Category | `tail1` | `tail2` | Mean(`tail1`,`tail2`) | `soup` | Δ (`soup` − mean) | `best_single` |
|---|---:|---:|---:|---:|---:|---:|
| Pass | 240 | 239 | 239.5 | **259** | **+19.5** | 316 |
| Truncation at token limit | 47 | 19 | 33.0 | **23** | **−10.0** | 14 |
| Formatting rejected | 0 | 0 | 0.0 | 0 | 0.0 | 0 |
| Syntax or indentation | 13 | 18 | 15.5 | **7** | **−8.5** | 14 |
| Wrong name or signature | 4 | 6 | 5.0 | 3 | −2.0 | 3 |
| Missing return | 0 | 0 | 0.0 | 1 | +1.0 | 0 |
| Runtime exception | 35 | 32 | 33.5 | **27** | **−6.5** | 10 |
| Wrong logic | 35 | 60 | 47.5 | 54 | +6.5 | 17 |

- **Item transitions `(tail1, tail2) → soup`:**
  - Both ingredients pass → soup passes **181**, fails **7**.
  - Exactly one passes → soup passes **59**, fails **44**.
  - Both fail → soup passes **19**, fails **64**.
- **Interpretation:** Souping acts as a strong regularizer against decoding/syntax brittleness—cutting `tail1`'s 47 truncations and `tail1`/`tail2`'s syntax and runtime crashes nearly in half—yielding +19.5 passes over the ingredient average, with some rescued outputs shifting into `wrong_logic` (+6.5). However, `best_single` (`1,416` parent updates, `425k` parent + `96.5k` tail MBPP targets) reaches `89.97%` on seen items vs `8.00%` on unseen items, and `soup` (`708` parent updates) reaches `73.64%` on seen items vs `8.00%` on unseen items. Improving MBPP Easy therefore requires broadening general Python problem-solving rather than memorizing the 446 catalog MBPP rows further.

## 5. Three concrete catalog-only SFT proposals (`<= 3e18` strict ledger)

All three proposals use only catalog datasets via `scripts.prepare_data` (`C_data = 0` rule-based filters, zero validation items, zero synthetic text) and keep the exact `split2-t50` budget (**`2,999,941,072,080,076,800` FLOPs**, `2 × (708 + 50) = 1,516` SFT updates):

1. **AST-curated single-function `magicoder` in `split2-t50` parents (targets `Wrong logic` 47.0% & `Runtime exception` 23.5%):**
   - Add a `scripts.prepare_data` source (`"registry": "magicoder"`) with a deterministic rule-based `filter` keeping only complete `<= 512`-token Python solutions that parse cleanly via `ast.parse`, define a top-level function with an explicit non-`None` `return`, use stdlib-only imports, and exclude multi-section prose tutorials (avoiding the uncurated noise of W44/W50 `magicoder:5`). Mix at low-to-moderate weight (e.g., `magicoder_func:3`) into the two `708`-update `stack512` parents while keeping the `50`-update `192`-pos tail unchanged (`gsm8k:16,mbpp:8,tinygsm:0.125`) so Arithmetic (`88.5%`) and Python Math (`71.5%`) remain anchored.
   - *Ledger:* `2 × (708 + 50) = 1,516` updates (`2,999,941,072,080,076,800` FLOPs).

2. **Complete-row `mbpp`/`tinygsm` at `seq=384` in the `50`-update `split2` tails (targets `Truncation` 20.0%, `Syntax/indentation` 6.1%, and `Missing return` 0.9%):**
   - The `192`-position tail clips `22.4%` (`100/446`) of MBPP rows and `70.4%` of TinyGSM rows before `<|assistant_end|>`, directly reinforcing truncated code and dangling indentation. Build complete-row `mbpp_384` and `tinygsm_384` sources via `scripts.prepare_data` (`filter` requiring `len(ids) <= 385` and terminal `<|assistant_end|>`, keeping `443/446` MBPP rows complete) and run the `50`-update tails at `max_seq_len=384, device_batch_size=16, batch_size=256` (`98,304` pos/update, `6,144` pos/microbatch).
   - *Ledger:* `2 × (708 + 50) = 1,516` updates (`2,999,941,072,080,076,800` FLOPs).

3. **Replace `mbpp:8` tail over-repetition with `mbpp:4` + signature-diverse short `magicoder` (`seq=192`/`384`, targets `Wrong name/signature` & memorization gap):**
   - Repeating 446 MBPP rows `16×` in parent and `8×` in tail drives `73.6%–90.0%` seen memorization without improving unseen performance (`8.0%`), while `tinygsm` teaches only 0-arg `solution()`. Use `scripts.prepare_data` (`"registry": "magicoder"`, rule-based `filter` selecting concise `<= 256`-token single-function Python solutions taking `>= 1` parameter with `return`, capped via `max_docs=2000`) and change the `50`-update tail mixture from `gsm8k:16,mbpp:8,tinygsm:0.125` to `gsm8k:16,mbpp:4,magicoder_short:2,tinygsm:0.125`, preserving calculator calls while broadening multi-argument signature and data-structure supervision right before evaluation.
   - *Ledger:* `2 × (708 + 50) = 1,516` updates (`2,999,941,072,080,076,800` FLOPs).

## Kuma provenance and reproduction

- **Scratch root:** `/scratch/bche/cs433-mbpp-analysis-9796ab9`
- **Slurm job:** `5272890` (`l40s`, `COMPLETED`, `00:04:45`, exit `0:0`)

```bash
ssh kuma 'bash /scratch/bche/cs433-mbpp-analysis-9796ab9/runner/collect.sh'
```
