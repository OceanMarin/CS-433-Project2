# W58 Decontamination Analysis of Submitted Lineages, Magicoder, and RL Sources

**Verdict: Zero residual exact-question, 13-gram problem-text, or MBPP function+assert contamination exists across all 6,244,899 training documents in the 11 audited sources.** Across the seven sources shared identically by both submission candidates ([`runs/submission-best/data_manifest.json`](../submission-best/data_manifest.json) and [`runs/submission-split2/data_manifest.json`](../submission-split2/data_manifest.json)), `scripts.prepare_data` already removed **16** validation-overlapping documents (`10` in `finemath_fullbudget`, `5` in `mbpp`, `1` in `tinygsm`). Independent re-scanning confirms **0** residual `data/val` hits on normalized exact question match, GPT-3 style 13-gram problem overlap, and MBPP `entry_point` + `assert` overlap. Bare 2- and 3-digit Arithmetic expressions (e.g., `15 * 1`, `36 + 4`, `51 - 66`) occur incidentally in **109 / 200** validation items across pretraining and SFT text (`59 / 200` with `= <answer>`), and excluding all 109 leaves scores intact: **48.60% -> 48.23%** on the W38 peak checkpoint, **45.40% -> 45.76%** on the W38 3-seed mean, **48.88% -> 47.49%** on `split2-r01`, and **47.76% -> 47.79%** (`+0.03 pp`) on the `split2` 3-soup mean.

---

## 1. How `scripts.prepare_data` Decontaminates and What It Removes Against `data/val`

Both submission candidates share byte-identical `data_manifest.json` files covering seven catalog sources (`fineweb`, `finemath_fullbudget`, `codeparrot_fullbudget`, `gsm8k`, `mbpp`, `tinygsm` 300k cap, `metamathqa`). All data preparation runs through fixed pipeline code (`scripts/prepare_data.py`, `nanochat/datapipe.py`, `scripts/decontaminate.py`, `nanochat/rl.py`).

### Exact Pipeline Mechanism (`file:line` references)

1. **Catalog enforcement and evaluation suite wiring (`scripts/prepare_data.py`)**:
   - `check_catalog` ([`scripts/prepare_data.py:182-191`](../../scripts/prepare_data.py#L182-L191)) restricts inputs to `SOURCES` (`L69-80`) for pretraining, `_sft_registry()` (`L92-106`) for SFT, and `PROBLEM_SOURCES` (`L172-174`, from [`nanochat/rl.py:44-48`](../../nanochat/rl.py#L44-L48)) for `--rl`.
   - `build_config` ([`scripts/prepare_data.py:194-210`](../../scripts/prepare_data.py#L194-L210)) defaults `suites=("data/val",)` (`L194`), attaches `exclude = rl_excluded_problems(name)` (`L207`, reading `nanochat/rl_exclude.json` via [`nanochat/rl.py:56-63`](../../nanochat/rl.py#L56-L63)) for `kind == "rl"`, and calls `build_source(...)` (`L208-209`).
   - CLI `main` ([`scripts/prepare_data.py:226-252`](../../scripts/prepare_data.py#L226-L252)) accepts hidden staff flag `--extra-suite` (`L234`) and passes `suites=["data/val"] + args.extra_suite` (`L247`) so graders can re-run the exact check against the hidden test suite.

2. **Per-source stage order (`nanochat/datapipe.py`)**:
   - Constants: `NGRAM, NGRAM_SHORT = 13, 8` ([`nanochat/datapipe.py:46`](../../nanochat/datapipe.py#L46)), `DECONTAM_BATCH = 16_384` (`L49`).
   - Text extraction: `doc_text(doc)` ([`nanochat/datapipe.py:85-96`](../../nanochat/datapipe.py#L85-L96)) reads the string directly for pretraining, or joins all message contents (including assistant messages and calculator tool-call parts) with `"\n"` for SFT and RL conversations.
   - Stage execution inside `build_source` ([`nanochat/datapipe.py:249-402`](../../nanochat/datapipe.py#L249-L402)):
     1. Read raw records and format with `to_doc(record)` (`L314-316`).
     2. Drop empty documents (`L317-319`) and optional user filter (`L320-322`).
     3. Exact within-source deduplication on `_doc_digest(doc)` = SHA-1 of `" ".join(doc_text(doc).split())` ([`nanochat/datapipe.py:236-243`](../../nanochat/datapipe.py#L236-L243), `L323-327`).
     4. RL pool exclusion check: if `exclude and key.hex() in exclude`, drop and increment `counts["contaminated"]` and `n_excluded` (`L328-331`).
     5. Batched n-gram decontamination (`decontaminate`, `L294-305`, `L332-336`): worker processes initialize `_INDEX = build_index(items, 13, 8)` via `load_suite` (`L139-143`) and flag each document via `doc_hits(t, _INDEX, 13, 8)` (`L145-146`). Flagged documents increment `counts["contaminated"]` and store up to 20 truncated (`text[:200]`) examples with `eval_items[:3]` (`L299-302`).
     6. Seeded shuffle, held-out `val` split, and post-split `max_docs` truncation (`L338-369`). Note that for SFT (`kind != "pretrain"`), all records are deduplicated and decontaminated before `train[:max_docs]` is taken (`L364-365`); thus `tinygsm` (`max_docs=300000`) decontaminated all 679,633 unique records in shard 0 before capping `train` at 300,000.
     7. Content SHA-256 hashing and manifest recording (`L375-398`), including `suite_signature(suite_dirs)` (`L123-128`) so changing the suite invalidates cached manifests (`L263-264`).

3. **N-gram matching logic (`scripts/decontaminate.py`)**:
   - Normalization: `WORD_RE = re.compile(r"[a-z0-9]+")` ([`scripts/decontaminate.py:29`](../../scripts/decontaminate.py#L29)) lowercases text, strips all punctuation/operators/underscores, and extracts alphanumeric tokens; `ngrams(text, n)` (`L31-33`) emits space-joined `n`-word windows.
   - Index construction (`build_index`, [`scripts/decontaminate.py:36-54`](../../scripts/decontaminate.py#L36-L54)): uses `text = item.get("prompt") or item["question"]` (`L44`), which excludes the `solution()` wrapper on `python_math` and excludes `"Your code should pass this test:\n..."` on `mbpp_easy` (see [`tasks/eval_suite.py:58-65`](../../tasks/eval_suite.py#L58-L65)).
     - Items with `>= 13` words (`147/147` `gsm8k_easy`, `199/200` `python_math`, `70/91` `mbpp_easy`; `416` items) are indexed by 13-grams (`L45`).
     - Items with `8–12` words (`1/200` `python_math`, `19/91` `mbpp_easy`; `20` items) fall back to 8-grams (`L45`).
     - Items with `3–7` words (`200/200` `arithmetic` at 5 words each, `2/91` `mbpp_easy` at 7 words each; `202` items) are indexed verbatim by their full normalized word string, with their lengths stored in `__short_lengths__` (`L46-50`).
     - `index.setdefault(g, item["id"])` (`L52`) keeps the first item ID when two items share an n-gram, though any document hitting `g` is still dropped.
   - Document check (`doc_hits`, [`scripts/decontaminate.py:57-65`](../../scripts/decontaminate.py#L57-L65)): extracts `WORD_RE` tokens from `text.lower()`, scans window sizes `{13, 8, *__short_lengths__}` (`L60`), and returns all matched item IDs.
   - Because `WORD_RE` strips `+`, `-`, `*`, `(`, `)`, and `build_index` indexes `item["prompt"]` (not `visible_tests`, `entry_point`, or `test`), `prepare_data` removes every verbatim/8-gram/13-gram problem-text overlap, **but** does not remove bare symbolic arithmetic expressions without `"What is ..."` (e.g., `90 * 37`) or standalone MBPP function definitions/test assertions without an 8/13-gram prompt match.

### Manifest Counts and Items Removed Against `data/val`

| Source | Kind | Raw | Deduped | Removed (`decontam` + `excl`) | RL `excluded` | Train | Val | Fingerprint (prefix) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `fineweb` | pretrain | 4,188,430 | 4,070 | 0 | — | 4,182,360 | 2,000 | `3ffcc40e161c` |
| `finemath_fullbudget` | pretrain | 1,046,800 | 0 | **10** | — | 1,044,790 | 2,000 | `b28693092798` |
| `codeparrot_fullbudget` | pretrain | 387,350 | 3,658 | 0 | — | 381,692 | 2,000 | `2f2a7185e74a` |
| `gsm8k` | SFT | 7,473 | 0 | 0 | — | 7,100 | 373 | `041b5f20507a` |
| `mbpp` | SFT | 474 | 0 | **5** | — | 446 | 23 | `b141a30b4cec` |
| `tinygsm` (300k cap) | SFT | 696,830 | 17,197 | **1** | — | 300,000 | 500 | `d9fe02320b57` |
| `metamathqa` | SFT | 240,000 | 6,291 | 0 | — | 233,209 | 500 | `1fdb072cdec5` |
| `magicoder` (W37/W44) | SFT | 38,284 | 0 | 0 | — | 37,784 | 500 | `bd343186f6f0` |
| `rl/gsm8k` | RL | 7,473 | 0 | **2** | 2 | 7,098 | 373 | `e03f6abf66c5` |
| `rl/mbpp` | RL | 474 | 0 | **32** | 32 | 420 | 22 | `8261ef1acc2f` |
| `rl/tinygsm` (50k cap) | RL | 696,830 | 17,197 | **55** | 55 | 50,000 | 500 | `063b14ebd412` |

Manifest-recorded `data/val` removals (16 total in the submission lineage):
- `finemath_fullbudget` (`10`): `arithmetic/1dc-1483`, `python_math/5iSfH79XU0fJS5xK`, `arithmetic/1dc-86` (2 docs), `gsm8k_easy/1091`, `arithmetic/1dc-549`, `arithmetic/2da-743`, `mbpp_easy/62` (2 docs), `mbpp_easy/49`. Note that `1dc-86` (`"What is (1 * 4) - 2?"` -> `"what is 1 4 2"`) and `1dc-549` (`"What is (4 + 7) - 9?"` -> `"what is 4 7 9"`) triggered false-positive drops on unrelated number sequences because `WORD_RE` strips parentheses and operators.
- `mbpp` (`5`): `mbpp_easy/397` (`get_median`), `mbpp_easy/15` (`split_upperstring`), `mbpp_easy/173` (`remove_extra_char` matching `remove_splchar` prompt), `mbpp_easy/72` (`sum_Square`), `mbpp_easy/328` (`rotate_right`). All five came from MBPP `train`/`prompt`/`validation` rows sharing an 8/13-gram description with a `test`-split item in `mbpp_easy`.
- `tinygsm` (`1`): `gsm8k_easy/733` ("Leo and Nora sold lemonade at a stand...").
- RL sources (`89` total): `rl_exclude.json` dropped `2` `gsm8k`, `32` `mbpp`, and `55` `tinygsm` rows matching the full evaluation pools (both validation and hidden test pools) prior to n-gram scanning, leaving `0` additional `decontaminate()` hits.

---

## 2. Independent Residual Overlap Measurement on `data/val` (638 Items)

Using [`scan.py`](scan.py) on Kuma's login node (CPU-only; no GPU jobs), we scanned **100% of built training documents** (`6,244,899` documents across all 11 sources) against all `638` validation items (`arithmetic`: 200, `gsm8k_easy`: 147, `python_math`: 200, `mbpp_easy`: 91) under six independent criteria:

1. **`pipeline_repro`**: exact re-implementation of `scripts/decontaminate.py` (`WORD_RE` 13/8/short-verbatim on `prompt || question`).
2. **`exact` (`exact_alnum_sub`, `exact_ws_sub`, `exact_user_turn`)**: substring containment of normalized problem/question text (`WORD_RE`-joined and whitespace-collapsed) or exact user-turn equality.
3. **`ngram13_prob`**: GPT-3 style 13-gram `WORD_RE` overlap on problem text (`prompt || question`, 416 items `>= 13` words).
4. **`ngram13_question` / `ngram13_ws`**: 13-gram overlap on full rendered `question` (including `mbpp_easy` `visible_tests`, excluding the 15-word `python_math` template prefix shared by all TinyGSM rows).
5. **`mbpp_ep_plus_assert`** (plus `mbpp_def_plus_assert`, `mbpp_ep_plus_call_cmp`, and standalone `mbpp_def_ep`): exact identifier `\b<entry_point>\b` (or `def <entry_point>(`) combined with whitespace-stripped `assert` statement from `visible_tests` or direct `assert` lines in `test` (filtering out generic EvalPlus `assert out == exp` wrappers).
6. **`arith_verbatim_clean`** (and **`arith_verbatim_with_ans`**): verbatim occurrence of any of the 187 binary expressions (`A + B`, `A - B`, `A * B`, `A × B`, `A x B`, `A plus/minus/times B` with word/number boundaries, excluding hex `0x...`, unary minus, and hyphenated/slash/colon date/ID tokens like `2024-05-12`) or 13 composite `1dc` expressions `(a op1 b) op2 c`, plus a stricter subset requiring `= <answer>` / `== <answer>` / `is <answer>` immediately after.

### Residual Overlap Counts Across All 11 Sources

| Source | Train Docs | `Pipe` | `Exact` | `NG13_Prob` | `NG13_Quest` (Artifact) | `MBPP EP+Assert` | `MBPP def(EP)` Only | `Arith Verbatim` (Clean) | `Arith + Ans` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fineweb` | 4,182,360 | 0 | 0 | 0 | 876 (2/91) | 0 (0/91) | 0 (0/91) | 774 (54/200) | 0 (0/200) |
| `finemath_fullbudget` | 1,044,790 | 0 | 0 | 0 | 5,457 (6/91) | 0 (0/91) | 141 (10/91) | 1,671 (104/200) | 285 (58/200) |
| `codeparrot_fullbudget` | 381,692 | 0 | 0 | 0 | 694 (3/91) | 0 (0/91) | 2,845 (16/91) | 44 (18/200) | 0 (0/200) |
| `gsm8k` | 7,100 | 0 | 0 | 0 | 0 (0/91) | 0 (0/91) | 0 (0/91) | 30 (15/200) | 5 (3/200) |
| `mbpp` | 446 | 0 | 0 | 0 | 16 (13/91) | 0 (0/91) | 7 (7/91) | 0 (0/200) | 0 (0/200) |
| `tinygsm` | 300,000 | 0 | 0 | 0 | 0 (0/91) | 0 (0/91) | 0 (0/91) | 108 (14/200) | 0 (0/200) |
| `metamathqa` | 233,209 | 0 | 0 | 0 | 0 (0/91) | 0 (0/91) | 0 (0/91) | 659 (25/200) | 382 (15/200) |
| **Union (7 submission sources)** | **6,149,597** | **0** | **0** | **0** | **7,043 (18/91)** | **0 (0/91)** | **2,993 (24/91)** | **3,286 (109/200)** | **672 (59/200)** |
| `magicoder` (W37/W44) | 37,784 | 0 | 0 | 0 | 43 (2/91) | 0 (0/91) | 30 (7/91) | 0 (0/200) | 0 (0/200) |
| `rl/gsm8k` | 7,098 | 0 | 0 | 0 | 0 (0/91) | 0 (0/91) | 0 (0/91) | 30 (15/200) | 5 (3/200) |
| `rl/mbpp` | 420 | 0 | 0 | 0 | 16 (13/91) | 0 (0/91) | 8 (7/91) | 0 (0/200) | 0 (0/200) |
| `rl/tinygsm` | 50,000 | 0 | 0 | 0 | 0 (0/91) | 0 (0/91) | 0 (0/91) | 16 (7/200) | 0 (0/200) |

*(Note: In `magicoder`, W37/W44 further filtered the 37,784 rows to the 8,567 rows fitting within 513 rendered tokens (`selection/512.json`); since all 37,784 rows have 0 hits on `Pipe`, `Exact`, `NG13_Prob`, `MBPP EP+Assert`, and `Arith Verbatim`, the 8,567-row subset has 0 hits on all of them as well. Also `mbpp_ep_plus_call_cmp` and `mbpp_def_plus_assert` were `0` across all 11 sources.)*

### Fraction of Each Validation Subset Affected

| Subset (`n`) | `Pipe` / `Exact` / `NG13_Prob` | `MBPP EP+Assert` | `NG13_Quest` (Artifacts) | `MBPP def(EP)` Only | `Arith Verbatim Clean` | `Arith + Ans` |
|---|---:|---:|---:|---:|---:|---:|
| `arithmetic` (`n=200`) | 0 / 200 (0.00%) | — | 0 / 200 (0.00%) | — | **109 / 200 (54.50%)** | **59 / 200 (29.50%)** |
| `gsm8k_easy` (`n=147`) | 0 / 147 (0.00%) | — | 0 / 147 (0.00%) | — | — | — |
| `python_math` (`n=200`) | 0 / 200 (0.00%) | — | — | — | — | — |
| `mbpp_easy` (`n=91`) | 0 / 91 (0.00%) | **0 / 91 (0.00%)** | 18 / 91 (19.78%)\* | 24 / 91 (26.37%)\*\* | — | — |

Per-source subset fractions for the non-zero auxiliary checks:
- `fineweb`: `arithmetic` `54/200` (27.00%) clean, `0/200` (0.00%) with answer; `mbpp_easy` `2/91` (2.20%) `NG13_Quest` artifact.
- `finemath_fullbudget`: `arithmetic` `104/200` (52.00%) clean, `58/200` (29.00%) with answer; `mbpp_easy` `6/91` (6.59%) `NG13_Quest` artifact, `10/91` (10.99%) `def(EP)`.
- `codeparrot_fullbudget`: `arithmetic` `18/200` (9.00%) clean, `0/200` (0.00%) with answer; `mbpp_easy` `3/91` (3.30%) `NG13_Quest` artifact, `16/91` (17.58%) `def(EP)`.
- `gsm8k`: `arithmetic` `15/200` (7.50%) clean, `3/200` (1.50%) with answer (`rl/gsm8k`: identical `15/200` and `3/200`).
- `mbpp`: `mbpp_easy` `13/91` (14.29%) `NG13_Quest` template artifact, `7/91` (7.69%) `def(EP)` (`rl/mbpp`: `13/91` and `7/91`).
- `tinygsm`: `arithmetic` `14/200` (7.00%) clean, `0/200` (0.00%) with answer (`rl/tinygsm`: `7/200` = 3.50% clean, `0/200` with answer).
- `metamathqa`: `arithmetic` `25/200` (12.50%) clean, `15/200` (7.50%) with answer.
- `magicoder`: `mbpp_easy` `2/91` (2.20%) `NG13_Quest` artifact, `7/91` (7.69%) `def(EP)`.

### Diagnosis and Example Hits Per Source

- **Why `NG13_Quest` (`*`) is 100% artifactual (not benchmark leakage)**:
  1. In `fineweb` (876 docs), `finemath_fullbudget` (5,457 docs), `codeparrot_fullbudget` (694 docs), and `magicoder` (43 docs), **all hits** come from 6 `mbpp_easy` `visible_tests` literals containing counting sequences or alphabet lists: `mbpp_easy/298` (`[1, 2, ..., 14]`: 4,754 FineMath, 531 CodeParrot, 389 FineWeb, 35 Magicoder), `mbpp_easy/265` (`['a', 'b', ..., 'n']`: 802 FineMath, 488 FineWeb, 173 CodeParrot, 9 Magicoder), `mbpp_easy/41` (`[1..10]==[2,4,6,8,10]`: 25 FineMath, 1 CodeParrot), `mbpp_easy/426` (`[1..10]==[1,3,5,7,9]`: 8 FineMath), `mbpp_easy/328` (`[1..10],3,4`: 1 FineMath), and `mbpp_easy/308` (`[1..6],[3,6,8,9,10,6]`: 1 FineMath).
  2. In `mbpp` (16 docs) and `rl/mbpp` (16 docs), hits occur because `tasks/mbpp.py` formats prompts with `"Your code should pass this test:\n"` (6 words), which combines with 7 generic problem-opening words (`"Write a function to find the..."`) to form a 13-gram across completely different tasks (e.g., `mbpp` train `first_Digit(5)==1` for factorial vs `mbpp_easy/479` `first_Digit(123)==1` for a plain integer).
- **Why `MBPP def(EP)` (`**`) without asserts is coincidental**:
  Generic Python names in `mbpp_easy` (`check`, `power`, `Sort`, `n_queens`, `even_Power_Sum`, `first_Digit`) match unrelated functions (`def check(` in 2,572 CodeParrot Django/utility files and 21 Magicoder web-app tasks). Even in `mbpp`/`rl/mbpp`, `even_Power_Sum(2)==272` (4th powers) and `even_Power_Sum` in `mbpp_easy/271` (`==1056`, 5th powers) are distinct problems sharing a function identifier; `mbpp_ep_plus_assert` is `0` everywhere.
- **Concrete Example Hits Per Source**:
  - `fineweb`: `part_00000.parquet:rg14:37` matches `arithmetic/2ds-1948` (`'51 - 66'` in a dog-breed page); `part_00000.parquet:rg1:50` matches `mbpp_easy/265` (`A B C D E F G H I J K L M N ...` navigation index).
  - `finemath_fullbudget`: `part_00000.parquet:rg14:69` matches `arithmetic/2da-1641` (`'36+ 4'`); `part_00000.parquet:rg14:489` matches `arithmetic/2ds-1605` (`'40-24'` with answer in an Examveda aptitude solution); `part_00000.parquet:rg22:607` matches `mbpp_easy/474` `def` name on LeetCode 0051 N-Queens.
  - `codeparrot_fullbudget`: `part_00000.parquet:rg10:32` matches `arithmetic/2dm-1117` (`'15 x 1'`); `part_00000.parquet:rg20:320` matches `mbpp_easy/56` (`def check(` in a Django test file). (Note: an initial regex matched hexadecimal `0x67` as `0 * 67` in 437 CodeParrot files; requiring whitespace around `x` reduced CodeParrot hits from 483 to 44.)
  - `gsm8k` / `rl_gsm8k`: doc `1327` matches `arithmetic/2ds-265` (`'50 - 11'` / `'50-11'` inside a multi-step balloon word problem); doc `6657` matches `arithmetic/2ds-855` (`19 - 4 = 15` inside a pond word problem); `rl_gsm8k` doc `4108` matches `arithmetic/2dm-513` (`'8 * 35'`).
  - `mbpp` / `rl_mbpp`: doc `15` matches `mbpp_easy/479` (`first_Digit` for factorial vs `mbpp_easy/479` for number); `rl_mbpp` doc `12` matches `mbpp_easy/420` `NG13_Quest` boilerplate (`Write a python function to find the ... Your code should pass this test`).
  - `tinygsm` / `rl_tinygsm`: `tinygsm` doc `8681` matches `arithmetic/2ds-1875` (`'70 - 10'` inside `solution()`); `rl_tinygsm` doc `2276` matches `arithmetic/2da-1641` (`'36 + 4'`).
  - `metamathqa`: doc `2135` matches `arithmetic/2ds-284` (`'60 - 48 = 12'` inside a playlist word problem).
  - `magicoder`: doc `11665` matches `mbpp_easy/265` (`a..n` Morse code dict); doc `15402` matches `mbpp_easy/56` (`def check(` in RBAC class).

---

## 3. Score Recomputation With Contaminated Items Excluded

Because `Pipe`, `Exact`, `NG13_Prob`, and `MBPP EP+Assert` each flag **0** validation items across all sources, scores under those criteria are unchanged. To test the strongest possible conservative bound, [`report.py`](report.py) recomputed official 4-subset-equal scores on:
- **48.60% candidate** (`w38-stack512-short-s123-s42-t100`, [`results/pretraining/bases/d14-check/d14-20-40-40-s123/d14-20-40-40-s123_w38-stack512-short-s42-t100_outputs.jsonl`](../../results/pretraining/bases/d14-check/d14-20-40-40-s123/d14-20-40-40-s123_w38-stack512-short-s42-t100_outputs.jsonl)) and its **W38 3-seed panel** (`s1`, `s2`, `s42`, mean **45.40%**).
- **W41b `split2` soups** on Kuma (`/scratch/bche/cs433-weight-averaging-6a85a28-w41b/results/split2-r0{1,2,3}.predictions.jsonl`: **48.88%**, **47.28%**, **47.11%**, mean **47.76%**, where `split2-r01` is the packaged `submission-split2` checkpoint).

| Model / Soup | Baseline (638 items) | Excl. 28 SFT `Arith` (610 items) | Excl. 59 `Arith+Ans` (579 items) | Excl. 109 All `Arith` Clean (529 items) | Unseen `Arith` Acc (`71/91` vs `159/200` etc.) |
|---|---:|---:|---:|---:|---:|
| **W38 peak (`s42`, 48.60%)** | **48.60%** | 48.35% (−0.25) | 47.69% (−0.91) | **48.23%** (−0.37) | 78.02% (71/91) vs 79.50% |
| W38 `s1` | 44.38% | 44.57% (+0.19) | 44.14% (−0.24) | 44.21% (−0.17) | 64.84% (59/91) vs 65.50% |
| W38 `s2` | 43.22% | 42.67% (−0.55) | 42.93% (−0.29) | 44.83% (+1.61) | 71.43% (65/91) vs 65.00% |
| **W38 3-seed mean** | **45.40%** | 45.20% (−0.20) | 44.92% (−0.48) | **45.76%** (+0.36) | 71.43% mean vs 70.00% |
| **`split2-r01` (48.88% sub)** | **48.88%** | 48.44% (−0.44) | 48.02% (−0.86) | **47.49%** (−1.39) | 65.93% (60/91) vs 71.50% |
| `split2-r02` | 47.28% | 46.93% (−0.35) | 47.50% (+0.22) | 48.51% (+1.23) | 71.43% (65/91) vs 66.50% |
| `split2-r03` | 47.11% | 47.26% (+0.15) | 47.15% (+0.04) | 47.37% (+0.26) | 72.53% (66/91) vs 71.50% |
| **`split2` 3-soup mean** | **47.76%** | 47.55% (−0.21) | 47.55% (−0.21) | **47.79%** (+0.03) | 69.96% mean vs 69.83% |

Excluding more than half of the Arithmetic suite (`109 / 200` items whose bare `A op B` form appears anywhere in the 6.15M training documents) changes the `split2` 3-soup mean from **47.76% to 47.79% (+0.03 pp)** and the W38 3-seed mean from **45.40% to 45.76% (+0.36 pp)**. Adding `magicoder` and the three `rl/*` sources adds 0 newly hit items (`all_sources_extended_clean` = identical `109` items). Thus, neither the 48.60% checkpoint nor the 47.76% / 48.88% `split2` soups depend on contamination.

---

## 4. What We Cannot Check (Hidden Test Suite) and Procedural Argument

- **What cannot be checked locally**: We do not have access to the grading hidden test suite (~1,240 problems drawn from the same four pools: GPT-3 `arithmetic`, `gsm8k_easy`, `python_math`, and `mbpp_easy`; see [`README.md` §4.1](../../README.md)). We therefore cannot directly run `scan.py` against hidden test items, nor verify whether any additional items in `finemath_fullbudget`, `mbpp`, or `tinygsm` share an 8/13-gram with hidden problems.
- **Why the hidden suite is protected by construction and procedure**:
  1. **Disjoint catalog splits (`tasks/*.py`, `scripts/prepare_data.py`)**: All training sources come solely from the fixed catalog (`data_flops = 0.0`, no synthetic or user-curated data, no custom filters). [`tasks/gsm8k.py:44`](../../tasks/gsm8k.py#L44) enforces `split == "train"`, and [`tasks/mbpp.py:14,20`](../../tasks/mbpp.py#L14-L20) enforces `splits in ("train", "validation", "prompt")` (never the `test` split `11–510`).
  2. **Upper bound from the staff pool exclusion list (`nanochat/rl_exclude.json`)**: For the fixed RL stage, course staff precomputed `rl_exclude.json` against the **entire evaluation pools** (`arithmetic`: 10,681; `gsm8k_easy`: 440; `mawps`: 1,315; `python_math`: 1,316; `mbpp_easy`: 274 — covering both `data/val` and the hidden test suite). Across the three post-training sources overlapping those benchmarks, `rl_exclude.json` flagged only **2 / 7,473** `gsm8k` rows (0.03%), **55 / 696,830** `tinygsm` rows (0.008%), and **32 / 474** `mbpp` rows (6.75%, of which `5` were already removed against `data/val`, leaving at most `27` cross-split prompt near-duplicates out of 446 `mbpp` train rows).
  3. **Symmetric grading-time decontamination (`scripts/prepare_data.py:234`, `README.md` §4.5)**: Graders re-run `scripts.prepare_data --extra-suite <hidden_suite>` using the exact same `WORD_RE` 13/8/short-verbatim algorithm verified here (`pipeline_repro = 0` on `data/val`).
  4. **Mechanism robustness**: On `arithmetic`, the model solves problems by emitting Python calculator calls (`nanochat/engine.py`) rather than memorizing `A op B` web occurrences, as demonstrated by nearly identical accuracy on unseen vs. incidentally-occurring expressions (`78.02%` vs. `79.50%` on W38 `s42`, `69.96%` vs. `69.83%` on `split2` mean).

---

## Reproduction (CPU Only)

- Scripts: [`scan.py`](scan.py), [`report.py`](report.py), [`run.sh`](run.sh).
- Kuma scratch artifacts: `/scratch/bche/cs433-decontamination-w58/{fineweb_scan,finemath_scan,codeparrot_scan,sft_rl_scan}.json` and `pretrain_rem.log`.
- Run on Kuma login node (`bash runs/decontamination/run.sh`, no GPU allocation).
