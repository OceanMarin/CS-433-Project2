# W26 — Arithmetic format and calculator behavior in the SFT tail

**Keep the existing tail recipe.** At the primary endpoint of tail update 75, the same-array control averaged **40.56%** overall and **56.67%** on Arithmetic across seeds 1, 2 and 42. The structured GSM8K selection averaged **37.71%** overall and **52.83%** on Arithmetic. The short MetaMathQA selection averaged **36.71%** overall and **50.17%** on Arithmetic. All four subset means fell in both interventions. The paired item intervals excluded zero for the overall declines, and the paired seed intervals included zero.

| Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall Δ pp | Paired item 95% CI | Paired seed 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Control | 40.56% | 56.67% | 36.96% | 63.50% | 5.13% | — | — | — |
| Structured GSM8K | 37.71% | 52.83% | 32.88% | 61.83% | 3.30% | −2.85 | [−4.93, −0.75] | [−11.63, +5.93] |
| Short MetaMathQA | 36.71% | 50.17% | 31.29% | 61.33% | 4.03% | −3.86 | [−5.91, −1.83] | [−12.48, +4.76] |

The primary comparisons are paired by seed and evaluation item against the same-array control. The item intervals use 20,000 stratified resamples within subsets with equal subset weight. The seed intervals use paired t intervals over three seeds. The [full paired report](evidence/REPORT.md) gives the other tail steps, per-checkpoint evidence, and the Arithmetic breakdown by operation and sign.

### Arithmetic at the primary endpoint

| Arm | Items with a calculator call | Correct among called | Negative-reference subtraction correct | Multiplication correct |
|---|---:|---:|---:|---:|
| Control | 476/600 (79.3%) | 332/476 (69.7%) | 5/72 (6.9%) | 82/129 (63.6%) |
| Structured GSM8K | 520/600 (86.7%) | 313/520 (60.2%) | 17/72 (23.6%) | 61/129 (47.3%) |
| Short MetaMathQA | 504/600 (84.0%) | 294/504 (58.3%) | 18/72 (25.0%) | 58/129 (45.0%) |

Both interventions increased calculator-call coverage and solved more negative-reference subtraction trials. Both also lost more multiplication trials than they gained on negative-reference subtraction. The called-item accuracy is descriptive because each arm called on a different set of items. The structured GSM8K rows accounted for 0.85–0.94% of consumed assistant targets, and the selected MetaMathQA rows for 1.41–1.62%. Continue matched pretraining comparisons with the existing final-recipe tail. In further Arithmetic diagnosis, the different movement by operation makes expression choice and the model's use of the calculator return worthwhile targets to trace on paired items.

### Validation-selected peaks

The highest observed three-seed means over updates 50, 75 and 100 were 40.56% at update 75 for control, 37.90% at update 100 for structured GSM8K, and 36.94% at update 50 for short MetaMathQA. At update 100, structured GSM8K was +0.12 pp overall against the same-step control (item 95% CI [−1.76, +2.01], seed [−5.81, +6.05]). This secondary comparison leaves the primary verdict unchanged.

## Training-only census

The scanner reads each built catalog train split with the official tokenizer and checks its SHA-256 against its pipeline manifest. Prompt length covers the first user message, excluding chat delimiters. The lexical computation cue requires one user and one assistant message, a calculation verb or question opening, and an infix expression or at least two numerical mentions and an operation word. The cue can count word problems, algebra and formatting instructions. The selector uses only built training rows. The standard pipeline applied decontamination when building the Magicoder audit corpus.

| Catalog source | Audited train rows | Prompt ≤16 | Prompt ≤32 | Prompt ≤48 | Computation cue ≤32 | Computation cue ≤48 | Rows with structured calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 7,100 | 1 | 405 | 2,631 | 0 | 0 | 7,009 |
| MetaMathQA | 233,209 | 18 | 9,877 | 74,023 | 12 | 104 | 0 |
| TinyGSM | 300,000 | 0 | 138 | 38,052 | 0 | 0 | 0 |
| SmolTalk | 46,000 | 4,817 | 12,997 | 18,941 | 11 | 24 | 0 |
| MBPP | 446 | 0 | 11 | 189 | 0 | 0 | 0 |
| Magicoder | 37,784 | 0 | 0 | 1 | 0 | 0 | 0 |

GSM8K, MetaMathQA, TinyGSM and MBPP come from the frozen W2 builds. TinyGSM has the W2 cap of 300,000 train rows. SmolTalk is the frozen 46,000-row baseline build. Magicoder uses a new, uncapped catalog build with 37,784 train rows and 500 held-out rows. The SmolTalk sample includes short arithmetic exercises in decimal addition and integer multiplication. The 24 candidates within 48 tokens under the broad cue also include prime-factor, polynomial and equation questions. The text arm uses the larger MetaMathQA pool with its numerical answer marker. These counts apply to the named builds.

In GSM8K, 6,655 rows had a last calculator return equal to the marked answer, 3,209 contained a numeric subtraction call, and 2,400 contained a numeric multi-operation or parenthesized call. These categories overlap. The selected GSM8K pool comprises 465 subtraction rows and 343 rows classified as compound or parenthesized, assigning overlapping rows to the compound group. The MetaMathQA shortlist contains short computation requests embedded in contextual questions, with paraphrases of some underlying problems. Across the audited builds, zero rows of 16 prompt tokens or fewer satisfied the lexical computation cue. This limits how directly the study addresses the 12–16-token Arithmetic prompts.

## Fixed-parent experiment

| Arm | Tail mixture intervention | Unique selected rows | Added row slots |
|---|---|---:|---:|
| `c` | Final-recipe control rerun | — | 0 |
| `g` | GSM8K with a ≤64-token user prompt, one or two structured calls, numeric subtraction or compound/parenthesized expression, last return equal to final answer, and full chat within 193 IDs | 808 | 2,048 |
| `m` | MetaMathQA with a ≤48-token user prompt matching the computation cue, distinct whitespace-normalized prompts, numerical answer marker and full chat within 193 IDs | 69 | 2,048 |

Both interventions append unchanged catalog rows to `gsm8k:16,mbpp:8,tinygsm:0.125`. Full passes are followed by a partial pass over the shortest rows. The equal row-slot dose is about 1.3% of the expanded mixture. The two sources have different target lengths and repetition rates. The report reads actual consumed assistant target shares from the checkpoints. The MetaMathQA source is declared at weight zero in the ordinary mixture so its fingerprint appears in the ledger. Its selected indices supply all of its training rows.

The GSM8K arm targets specific tool behavior. W20 added all complete one- or two-call rows and lost 2.63 overall points at update 75. The new selection may reinforce building subtraction or compound expressions and transferring the last numerical tool result into the final answer. The MetaMathQA arm tests whether shorter calculation requests with marked numerical answers help the model map the request to the intended operation. The smaller and partly paraphrased pool limits the diversity of those examples.

All nine tails start from the frozen W2 d14 parents `double-s{1,2,42}` at update 1,416 and share the W20 runner, seeded mixture ordering and target counters. The fresh optimizer uses embedding, unembedding and matrix LRs of 0.3, 0.008 and 0.02, initial LR fraction 0.4, a 150-update schedule, 98,304 positions per update, and a stop at update 100. The official evaluator runs at tail updates 50, 75 and 100. The primary endpoint is update 75, with 2.997140529630413e18 total training FLOPs. Update 100 reaches 2.999941072080077e18, within the strict 3e18 cap. The report presents validation-selected peaks separately.

## Reproduction

Stage this directory as `runner/` inside a fresh Kuma scratch root. From that root, run the following.

```bash
bash runner/inputs.sh
source runner/setup.sh
"$python" "$runner/select_rows.py" gsm8k metamathqa > "$root/selection-census.json"
"$python" "$runner/select_rows.py" tinygsm smoltalk mbpp magicoder > "$root/other-census.json"
bash "$runner/prepare.sh"
bash "$runner/submit.sh" --test-only
bash "$runner/submit.sh"
```

The audit and preflight verify protected code and evaluator hashes, W20 and final SFT source hashes, tokenizer identity, training file hashes, the fixed parents' ledgers, selected-row counts and unmodified content, and the full FLOP projection. Each array task rechecks the frozen study inputs and its parent before training. The train index lists, category counts, mixture descriptions and fingerprints are in the scratch `preflight.json` and the census files. Per-run receipts are under `selection/`.

## Run evidence and catalog

All nine tasks in Kuma array `5237069` completed with exit code `0:0` in 4:35–6:00 per task. Array index modulo three selects `c/g/m`, and integer division selects seed `1/2/42`. The scratch root is `/scratch/bche/cs433-sft-arith-format-ctx_ddc37f35396a`.

The collector verified all 27 official evaluations against the fixed solver configuration and checkpoint ledgers, and the catalog packager verified all 36 saved ledgers, including the nine unevaluated update-25 checkpoints. At tail updates 25, 50, 75 and 100 the lineage totals are 2.991539444731085e18, 2.994339987180749e18, 2.997140529630413e18 and 2.999941072080077e18 FLOPs, respectively. The staging directory `catalog/` contains 81 files under the recipes `w26-control`, `w26-gsm8k-structured` and `w26-metamathqa-short`. Each evaluated checkpoint has a score receipt, 638 item outputs and checkpoint metadata.

Collect and render the paired report on Kuma with the following commands. Run `stage_catalog.py` from the study runner after generating both files to build the catalog archive.

```bash
source /scratch/bche/cs433-sft-arith-format-ctx_ddc37f35396a/runner/setup.sh
"$python" "$runner/report.py" collect "$root" > "$root/collected.json"
"$python" "$runner/report.py" markdown "$root" > "$root/report.md"
"$python" "$runner/stage_catalog.py" "$root"
```
