# W17 arithmetic-dense pretraining

**Neither arithmetic-dense pretraining arm cleared the +3 pp five-seed promotion gate against W2.** Across all 15 checkpoints (SFT seeds 1, 2, 42, 3, 4 × tails 50, 75, 100), W2 averaged **37.71%**, Arm A averaged **36.37%** (**−1.34 pp**, paired item 95% CI [−2.75, +0.05], paired SFT-seed 95% CI [−6.73, +4.06]), and Arm B averaged **37.37%** (**−0.34 pp**, paired item 95% CI [−1.72, +1.04], paired SFT-seed 95% CI [−2.41, +1.72]). At tail 75 alone, W2 averaged **38.36%**, Arm A **35.60%** (−2.77 pp), and Arm B **38.33%** (−0.03 pp). Max lineage FLOPs is 2.999941072080077e18 (within 3e18).

## W2 reference

Both tasks of Kuma array `5234981` completed successfully. The deployed W10b historical SFT runner used the original W2 `d14:4737` base with only seed and array routing changes. Task 0 ran SFT seed 3 and task 1 ran seed 4.

Kuma evaluation directory: `/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e/d14/results`. Each seed writes `t-s{seed}-{50,75,100}.json`, the corresponding `.predictions.jsonl`, and `.calls.json`.

| SFT seed | Tail 50 | Tail 75 | Tail 100 |
| ---: | ---: | ---: | ---: |
| 3 | 39.29% | 41.73% | 39.77% |
| 4 | 32.39% | 31.42% | 33.35% |

| W2 endpoint | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five seeds × three tails | 37.71% | 50.47% | 34.78% | 61.27% | 4.32% |
| Five seeds at tail 75 | 38.36% | 52.80% | 34.83% | 61.20% | 4.62% |

The [15-checkpoint report](evidence/w2-matched.md) verified the evaluator configuration, predictions and compute ledgers. W2 common held-out BPB was 1.029535 on FineWeb, 0.681865 on FineMath and 0.443802 on CodeParrot, using 10,485,760 positions per source. W2 averaged 157.20 of 200 arithmetic items with a calculator call, 212.13 calls and 3.00 correct items answered without a call across all 15 checkpoints. The tail-75 means were 156.00 items with a call, 201.60 calls and 2.60 correct items answered without a call.

## Selection and run design

The corpus uses the first 10 FineWeb and first 12 FineMath-4+ catalog shards. Jed jobs `42607861` and `42608269` were superseded by `42608421` and `42608422` after parser and benchmark-marker fixes. The second build failed on a stale buffered spill read between catalog shards. Jed job `42626709` finished ranking the candidates and failed during the build. Recovery job `42627136` reused its revision-checked ranking, streamed each catalog source as one logical part through the unchanged course pipeline, and audits every output document against its selected text hash. Job `42627137` stages the recovery output after those checks pass.

The 22-shard ranking found 141,477 distinct eligible documents with a positive arithmetic score, totaling 377,949,208 BPE tokens before course decontamination. FineWeb supplied 2,606 documents and 8,038,029 BPE tokens. FineMath supplied 138,871 documents and 369,911,179 BPE tokens.

| Arm | Fetched-token mixture |
| --- | --- |
| A | 20% data from the top 75% of arithmetic-positive documents per catalog source, 40% W2 FineMath, 40% W2 CodeParrot. Within the selected 20%, each catalog source receives a share proportional to its audited training BPE capacity including BOS. FineMath ranking excludes exact duplicates of the selected FineWeb documents. |
| B | 10% W2 FineWeb, 50% top half of unique eligible FineMath documents, 40% W2 CodeParrot. The halving is by document count and ties use ascending text SHA-256. The median may include documents with zero verified calculations. |

The [frozen mixture](evidence/arms.json) allocates 0.2977% of all fetched tokens in A to selected FineWeb and 19.7023% to selected FineMath. At the nominal training position budget, A's selected exposure is approximately 3.15 times its BPE-plus-BOS capacity. B's selected FineMath exposure is approximately 1.12 times its capacity. These ratios use scheduled positions and target source weights. Final loader epochs are reported from the trained checkpoints.

The rule ranks the original document by weighted calculation density per character. Distinct verified equations and checked table totals contribute one point. Equations earn one extra point each for worked-solution and price cues, two each for a nearby cue naming the same operation and a signed result, and one for subtraction with a negative result. A distinct verified parenthesized expression with at least two operations contributes four points. The scorer uses exact rational arithmetic. The audit records the share of documents and BPE tokens that contain each pattern.

The pipeline keeps whole catalog documents, discards W2 held-out digests and named forbidden-source hits in raw URL metadata or text, and excludes pages with explicit worksheet-generator paths or generated-solution disclosures. It then applies the standard course overlap removal. A separate 13-word check scans each selected train and holdout split against all eligible released validation questions. This check covers exact normalized spans. The provenance screen covers named sources and explicit generator markers. Unmarked derivations outside the released suite and undeclared generation remain unverified.

Jed build `42627136` and staging job `42627137` completed. The independent audit checked 6,202 normalized 13-grams from the 638-item validation suite. The standard pipeline removed 0, 4 and 8 contaminated documents respectively from the selections below. The two FineMath selections overlap, so their removal counts can include the same original document. Every surviving document matched its selection membership. The text scan found zero forbidden-source or generated-content marker hits in either split.

| Selected source | Train documents | Train BPE tokens | BPE tokens in arithmetic-positive train documents | Train / holdout 13-gram matches |
| --- | ---: | ---: | ---: | ---: |
| FineWeb arithmetic-positive | 1,759 | 2,347,969 | 2,347,969 | 0 / 0 |
| FineMath arithmetic-positive | 102,149 | 155,384,055 | 155,384,055 | 0 / 0 |
| FineMath top half | 625,008 | 1,112,990,462 | 368,522,301 | 0 / 0 |

Arm B's top half contains 138,379 arithmetic-positive training documents, 22.14% of documents and 33.11% of tokens. All arithmetic-positive documents rank ahead of zero-score documents. The remaining places in the top half were filled by zero-score documents in stable hash order. The [ranking receipt](evidence/selection.json), [pattern breakdown](evidence/selected-pool.md) and [output checksums](evidence/outputs.sha256) identify the inputs and the audited corpus.

### Review of 20 training documents

The audit takes the ten lowest text SHA-256 hashes from each arithmetic-positive Arm A source. Topic labels describe the page opening. Pattern counts come from the full document and can reflect related questions, comments or other material within the same page. FineWeb often contributes isolated computation in broader prose. FineMath contributes more worked-example and question-and-answer formats.

| Source | Text SHA-256 prefix | BPE tokens | Page opening | Verified patterns |
| --- | --- | ---: | --- | --- |
| FineWeb | `001a8aa5bab7f280` | 440 | Year 2 classroom learning update | 1 equation |
| FineWeb | `0076d6ef4db55185` | 1,368 | Numerology commentary | 3 equations, 1 with an operation cue |
| FineWeb | `00c4d741d2bc8440` | 3,251 | Hydrogen fuel discussion quoting Jules Verne | 1 parenthesized multi-step expression |
| FineWeb | `00cc1d7cd21d0ec0` | 204 | Forum discussion of quarterback statistics | 1 equation |
| FineWeb | `00f501bb0236ed13` | 818 | Lecture on contingent truth | 1 equation |
| FineWeb | `00fa9d4e762a5f6b` | 270 | Music news about Run River North | 1 equation |
| FineWeb | `0112e3b0ad427707` | 341 | First-grade addition lesson on doubles | 5 equations with operation cues |
| FineWeb | `011c3169f248f112` | 6,507 | Automotive discussion of rotating mass | 3 equations with operation cues |
| FineWeb | `01216d2f9593b4b6` | 1,412 | Contract bridge article on responding to weak twos | 1 equation |
| FineWeb | `012bf24a68376946` | 2,101 | Essay on religious symbolism of 108 | 2 equations and 2 parenthesized multi-step expressions |
| FineMath | `000054defebe0e8b` | 355 | Solved word problem on page numbering | 1 equation |
| FineMath | `00033600afffe523` | 1,673 | Coterminal angles and related worked questions | 5 equations, including signed negative subtraction |
| FineMath | `0003999c49e71f4d` | 782 | Brain teaser mixing nonstandard puzzle equalities with explanations | 8 verified equations across the full page |
| FineMath | `0003b035298dc78d` | 2,259 | Chemistry Q&A on orbitals and electron counts | 4 equations |
| FineMath | `0004d9fa267625dc` | 1,207 | Number sense discussion | 1 equation with a worked-solution cue and an operation cue |
| FineMath | `000522190e303a96` | 1,501 | Racing-simulator forum discussion with an arithmetic exchange | 2 equations, with worked-solution and operation cues |
| FineMath | `00057d9176976fe2` | 679 | Lamp and shade production problem with time and price data | 1 equation |
| FineMath | `00062a92e8fa431d` | 2,752 | Worked tutorial on ratios and rates | 2 equations, with worked-solution and operation cues |
| FineMath | `0006489394bc2495` | 1,349 | GMAT forum fuel-rate word problem | 1 parenthesized multi-step expression |
| FineMath | `00066440fb94bdc3` | 780 | Geometry proof and related questions | 2 equations, 1 with an operation cue |

## Reproduction

Start from the course checkout and fixed tokenizer referenced by `build-jed.sh`. Place `arith_selection.py`, `audit.py`, `build.py`, `build-jed.sh`, `stage-jed.sh` and `../pretrain-selection-d14/protected.json` in the study's Jed runner directory. The build uses the catalog reader, source checks and course data builder used by `scripts.prepare_data`. It records SHA-256 for each raw shard, each membership and the course-built output files, then writes the generated data config and audit alongside the candidate receipts.

Run `submit-w2.sh` on Kuma with `setup.sh`. Once the Jed audit and staging jobs complete, the same Kuma runner directory can use `submit-arms.sh a b` with `base.py` and `train.sh`. The launch freezes A's mixture from the audit, checks the selected manifests, and uses the historical W10b SFT wrapper for all five seeds. Each base returns common held-out BPB before its dependent SFT array starts. Execute `report.py` with the deployed setup environment and the run root plus the completed arm tags to verify checkpoints and compute the matched statistics. The report's `pool` mode renders audited counts and pattern shares, and `new-w2` renders the six new W2 checkpoint rows.

Each scheduled arm uses 4,737 d14 updates, 524,288 pretraining positions per update, warmdown 0.25 and initialization seed 42. The budget is `2.830116177932452e18` pretraining FLOPs and `2.999941072080077e18` total at tail 100, as preflighted for W2. CPU rule selection declares zero data FLOPs. The repeat with initialization seed 123 is conditional on a primary gain of at least 3 percentage points and a positive lower endpoint for the paired item interval.

## Training and evaluation status

| Arm | Kuma pretraining | Kuma SFT array | Primary (15 ckpts) | Tail 75 | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| W2 | Historical `d14:4737` | `5234981` (seeds 3, 4) | 37.71% | 38.36% | — |
| A | `5235984` (`0:0`) | `5235986` (`0–4`, `0:0`) | **36.37%** | 35.60% | Below criterion |
| B | `5235988` (`0:0`) | `5235990` (`0–4`, `0:0`) | **37.37%** | 38.33% | Below criterion |

### Matched evaluation and paired changes

| Base vs W2 | Endpoint | Metric | Change (pp) | Item 95% CI | SFT seed 95% CI |
|---|---|---|---:|---|---|
| A | Primary (5×3) | Official | **-1.34** | [-2.75, +0.05] | [-6.73, +4.06] |
| A | Tail 75 (5) | Official | -2.77 | [-4.56, -0.96] | [-8.08, +2.55] |
| B | Primary (5×3) | Official | **-0.34** | [-1.72, +1.04] | [-2.41, +1.72] |
| B | Tail 75 (5) | Official | -0.03 | [-1.88, +1.78] | [-4.15, +4.10] |

### Common held-out BPB (10,485,760 positions per source)

| Base | FineWeb | FineMath | CodeParrot | Final loader epochs |
|---|---:|---:|---:|---|
| W2 | 1.029535 | 0.681865 | 0.443802 | fineweb=1, finemath_fullbudget=2, codeparrot_fullbudget=2 |
| A | 1.737796 | 0.681846 | 0.441577 | fineweb_arith=10, finemath_arith=10, finemath_fullbudget=2, codeparrot_fullbudget=2 |
| B | 1.068582 | 0.668236 | 0.434662 | fineweb=1, finemath_arith_half=4, codeparrot_fullbudget=2 |

### Validation-selected checkpoint peaks

- W2: peak single checkpoint 41.73% (seed 3, tail 75).
- A: peak single checkpoint 41.42% (seed 1, tail 100).
- B: peak single checkpoint 40.78% (seed 42, tail 75).
