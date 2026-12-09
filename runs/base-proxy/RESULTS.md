# W30 — Pretraining-only proxy for fixed-recipe SFT

**No aggregate proxy beat the mean-only predictor on held-out d14 bases.** At tail step 75, predicting the mean of the other two historical d14 bases gave **3.93 pp** mean absolute error (MAE). Conditional answer BPB came closest at **4.23 pp**. Targeted BPB ranked all three bases correctly, but two bases were nearly tied on the proxy despite a 3.38 pp SFT gap. Fitting that pair and extrapolating to the third base produced a **610.76 pp** leave-one-base-out MAE, a failure of score calibration. The two-shot MBPP subscore is the strongest exploratory signal at **3.08 pp** MAE. It rests on three bases, a small number of solved items, and inspection of 16 metrics. It has no independent confirmation.

**Use the probes to diagnose changes in the skills targeted by pretraining.** Record the same fixed probes on each candidate and its contemporaneous control before SFT. Check arithmetic and math measures for math-data changes and MBPP and Python measures for code-data changes. Carry planned candidate-control pairs through fixed-recipe SFT. Accumulate prospective d14 pairs before using any proxy to rank, drop, or promote candidate bases.

## Results across matched bases

Spearman ρ is positive when higher two-shot accuracy or lower BPB predicts higher official score. The null MAE comes from predicting each held-out base with the other bases' mean within its cohort.

| Proxy | d14 final recipe, tail 75, n=3 ρ | d14 LOO MAE (pp), null 3.93 | d12 Combo B, tail 75, n=7 ρ | d12 LOO MAE (pp), null 2.91 |
| --- | ---: | ---: | ---: | ---: |
| Two-shot macro accuracy | 0.500 | 6.41 | 0.071 | 3.44 |
| Conditional answer BPB | 0.500 | 4.23 | 0.393 | 2.68 |
| Targeted pretraining BPB | 1.000 | 610.76 | 0.071 | 3.23 |
| General pretraining BPB | 0.500 | 4.23 | 0.143 | 3.17 |
| Two-shot MBPP accuracy | 1.000 | 3.08 | −0.291 | 2.97 |

The historical d14 SFT means were **39.55%** for W2, **36.18%** for the mixed seed-123 base, and **31.97%** for 60/40/0. In the same order, targeted BPB was **0.64371**, **0.64440**, and **1.01864**. The perfect rank captures this ordering and leaves the score scale unresolved. In the separate committed-wrapper pair, W2 scored **37.11%** and the cold rebuild scored **30.23%**, a **6.88 pp** difference with paired item 95% interval **[+4.72, +9.07]** and paired SFT-seed interval **[−0.92, +14.68]**. Answer BPB ranked that pair correctly. The two-shot macro and both pretraining BPB means favored the cold base.

The historical d14 two-shot MBPP subscore beat the mean-only predictor at steps 50, 75, and 100. W2, the mixed seed-123 base, and 60/40/0 answered **4, 2, and 1 of 91** MBPP items, respectively. All three endpoints reuse the same three bases and their SFT trajectories. GSM8K answer BPB also ranked all three bases at step 75, with **3.97 pp** MAE. In the seven-base d12 Combo B cohort, the modest conditional-answer improvement at step 75 reversed at step 100 (**4.60 pp vs 2.99 pp**). The full report gives all 37 proxy rows, three-seed targets, metric-level rank and LOO tables, paired intervals, and validation-selected peaks. [Generated analysis](catalog-report.md)

## Fixed probe battery

| Candidate | Measurement | Coverage |
| --- | --- | --- |
| Two-shot score | Two short catalog examples precede each plain-text question. The base generates greedy completions up to 24 tokens for math and 80 for code. The scorer checks the completion against the public validation item. | All 638 items, with equal subset weights and a result for each subset. The shots are from built GSM8K train for both math subsets, TinyGSM train for Python Math, and MBPP train for MBPP Easy. GSM8K shots use the catalog's final numeric answers. |
| Conditional answer BPB | Score the catalog answer after its question, up to sequence position 512. Compute BPB over assistant text tokens and average the three source values equally. | 128 GSM8K, 128 TinyGSM and 23 MBPP items from the catalog SFT holdouts. Selection uses a fixed hash order over row indices. GSM8K tool markup and duplicated tool parts are omitted. |
| Targeted pretraining BPB | Equal mean of FineMath pages with at least four arithmetic operator patterns in the first 1,000 characters and CodeParrot files up to 1,400 bytes containing a top-level Python function. | 128 FineMath and 53 CodeParrot documents from W2 held-outs, hash-ordered and capped at 384 scored tokens per document. |
| General pretraining BPB | Equal mean of per-source BPB on the first tokens of hash-ordered held-out documents. | 128 documents per source from W2 FineWeb, FineMath and CodeParrot, capped at 384 scored tokens per document. |

The study uses the frozen tokenizer. The few-shot prefixes depend only on the training examples and public question text. Neither validation references nor generated completions enter training or a fitted item-level classifier. The official solver and its configuration remain unchanged. The probe has no optimizer, SFT, RL, or training FLOP charge. The fixed probes are for comparison across base weights and do not measure the official score of a submitted model.

The answer probe measures how readily each base predicts the solution text the final recipe teaches. The targeted probes measure arithmetic and short Python familiarity. The generation probe tests whether that familiarity is usable with a small amount of in-context supervision. Their value depends on ranking held-out bases that share the final SFT protocol. In particular, W2 and its cold rebuild had nearly identical broad BPB and substantially different downstream scores. [Cold rebuild](../d14-cold-rebuild/RESULTS.md) · [Variance audit](../variance-audit/RESULTS.md)

## Matched analysis

`targets.py` verifies the official item IDs, subset assignments, item correctness and catalog scores before extracting 36 complete three-seed panels across 13 indexed bases. The report joins by base identity, separates depth, recipe, SFT checkpoint step, SFT settings and base FLOP tier, and uses seeds 1, 2 and 42 within every panel. The d14 historical final-recipe group comprises W2, the seed-123 20/40/40 base, and the 60/40/0 base. The cold comparison uses committed-wrapper scores for both W2 and cold, consistently with W22. Earlier Combo B and sl192 panels are secondary transfer evidence. Single-seed, unmatched, and depth-only observations cannot fill a three-seed cohort.

The report gives Spearman rank correlation within each comparable group. For groups with at least three bases, it fits an intercept and a nonnegative slope per metric, leaving one whole base out, and compares absolute prediction error with the other bases' mean. It reports the fixed step-75 comparison separately from the validation-selected step 50/75/100 peaks. Paired item intervals resample within each subset over shared items, and paired seed intervals use the three SFT seeds. Neither interval estimates variation across new pretraining lineages.

## W17 and W18 pre-SFT readout

The follow-up applies the frozen W30 inputs to both update-4,737 arms from each study. The base checkpoints and metadata were read from the original study paths. W30 wrote its receipts to its own scratch root.

| Base | Two-shot macro % | Answer BPB | Targeted BPB | General BPB | Arithmetic two-shot / 200 | MBPP two-shot / 91 | Arithmetic-target BPB | Python-target BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W2 reference | 3.40417 | 0.59678 | 0.64371 | 0.76014 | 12 | 4 | 0.70515 | 0.58227 |
| W17 A | 9.69924 | 0.66204 | 0.62573 | 0.99567 | 58 | 4 | 0.66767 | 0.58379 |
| W17 B | 5.63965 | 0.57762 | 0.62668 | 0.76576 | 26 | 3 | 0.68003 | 0.57332 |
| W18 A | 5.67013 | 0.76209 | 1.38385 | 1.29909 | 11 | 1 | 0.75404 | 2.01366 |
| W18 B | 2.19479 | 0.63904 | 0.71330 | 0.81301 | 10 | 1 | 0.73949 | 0.68711 |

W17's arithmetic-focused changes improved both arithmetic proxies. A answered **58/200** and B answered **26/200**, against **12/200** for W2. Arithmetic-target BPB improved by **0.03748** for A and **0.02512** for B. A also had worse conditional answer and general BPB than W2. The two-shot gains measure the sampled arithmetic capability with the frozen prompts and leave final-recipe transfer to the paired SFT run. [W17 study](../pretrain-arith/RESULTS.md)

W18's MBPP two-shot count fell from **4/91** on W2 to **1/91** on both A and B. Short-Python BPB rose from **0.58227** to **2.01366** on A and **0.68711** on B. A's higher macro score was driven by Python Math, where it solved **24/200** against **1/200** on W2. These results flag diverging code subskills and give a specific comparison to check in paired SFT. [W18 study](../pretrain-code-select/RESULTS.md)

## Provenance and execution

Kuma scratch root is `/scratch/bche/cs433-base-proxy-ctx_0c5f933766ed`. Preflight verified the two tokenizer files, the frozen evaluator checkout, semantic equality of the validation JSONL against the repository copy, and all 37 base metadata ledgers. It recorded source catalog fingerprints and hashed the probe inputs. The 36 catalog paths are keyed to `base-weights.sha256`. Eleven have a standalone catalog weight file, so W30 links each weight and its checked-in base metadata into its own loader directory. W30 includes the separately archived cold d14 base. The scorer verifies the weight SHA-256 and the base ledger before scoring.

| Slurm job | Scope | GPU request | Time limit |
| --- | --- | --- | --- |
| `5238770_0` | First shard of frozen bases | One L40S | Completed, 12 min 13 s |
| `5238770_1` | Second shard of frozen bases | One L40S | Completed, 9 min 55 s |
| `5239565` | W17 A/B and W18 A/B read-only follow-up | One L40S | Completed, 3 min 54 s, exit `0:0` |

Both array tasks exited `0:0`. The collector verified 37/37 compatible receipts for probe SHA-256 `1bd95fd94bb34a4f4601c5b17456254772ff56eb55c8dc54ba60d898db9b86a1`. A catalog base took **15–47 seconds** including hash verification, loading, and scoring. The first follow-up allocation, `5239557`, stopped at startup when Slurm's spooled script could not resolve the sibling setup script. The retry invokes the original script by absolute path.

### Collect the catalog results

Render the receipt table, correlations, leave-one-base-out errors, and paired intervals.

```sh
ssh kuma 'r=/scratch/bche/cs433-base-proxy-ctx_0c5f933766ed; bash "$r/runner/collect.sh"'
```

Render the separate W17 and W18 comparison against the checksum-matched W2 probe.

```sh
ssh kuma 'r=/scratch/bche/cs433-base-proxy-ctx_0c5f933766ed; python3 "$r/runner/followup_report.py" "$r"'
```

### Score a new base

W17, W18, W21, W23, W24 and W29 can call this from an existing Kuma GPU allocation as soon as the base and its native metadata are saved. Use an output path in the calling study's own scratch root and use the same procedure on its control.

```sh
r=/scratch/bche/cs433-base-proxy-ctx_0c5f933766ed
bash "$r/runner/run.sh" single /absolute/path/model_004737.pt /own/study/base-proxy.json --id study-arm
```

For a fresh W30 reproduction, generate the targets from the repository root with `python runs/base-proxy/targets.py . runs/base-proxy/targets.json`. Stage that JSON, the two catalog inventory files, the metadata paths named by `checkpoints.csv`, and the repository suite under `validation/` in a fresh scratch root. Copy this study's shell and Python files under `runner/`, then run `bash runner/prepare.sh` and `bash runner/submit.sh`.
