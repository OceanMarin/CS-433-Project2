# W46 Calculator-Use SFT Validation (Gemini)

**Submitted to Kuma (`/scratch/bche/cs433-tooluse-gemini-w46`); Slurm jobs `5259781` (`w46-screen`), `5259783` (`w46-gate`), `5259785` (`w46-extend`) queued.** Following review, `parent_nomm` (overlapping Sol `parent-gsm24`: parents `5252151`, tails `5252632`) and fresh control/`tail_clean` parents were dropped in favor of a three-arm design pairing against frozen strict-deterministic W38/W42 baselines:

1. **`tail_clean_stacked`**: reuses the six strict-deterministic W38/W42 `stacked` parents read-only (`w2-stacked-s1/s2/s42` in W38, `stacked-s3/s4/s5` in W42; paired control: W38/W42 deterministic `stacked` tails, **41.11%** 6-seed tail 25), applying the `tail_clean` tail (`256 × 24 / 384`, `100/100` updates, `gsm8k:12,mbpp:8,tinygsm:0.25` + `gsm8k_short12:32`).
2. **`tail_clean_stack512`**: reuses the six strict-deterministic W38/W42 `stack512` parents read-only (`w2-stack512-s1/s2/s42` in W38, `stack512-s3/s4/s5` in W42; paired control: W38/W42 deterministic `stack512` tails, **42.80%** 6-seed tail 25), testing whether `tail_clean` stacks on top of the current best `512`-position parent.
3. **`parent_curric`**: trains new deterministic two-stage parents (`1a`: `1,062/1,416` stacked mix at `0.8 -> 0.4` LR; `1b`: `354/354` `gsm8k:24,mbpp:4,tinygsm:1` with `--load-optimizer 1` at `0.4 -> 0.0` warmdown) + standard tail (`192 × 32 / 512`, `100/150` updates, `gsm8k:16,mbpp:8,tinygsm:0.125`), paired against W38/W42 deterministic `stacked` tails.

All runs screen first on SFT seeds **`1, 2, 42`** (`--array=0-8%6` on `-A cs-433 --qos=academic -p l40s`), followed by a dependent Slurm gate job (`--dependency=afterok:<screen>`) that automatically extends an arm to seeds **`3, 4, 5`** (`--array=0-8%6 --dependency=afterok:<gate> --kill-on-invalid-dep=yes`) **only if** its paired 3-seed mean delta at **tail 25 or tail 75** is `>= +1.0 pp` over its control (and for `parent_curric`, also clears the parent kill criterion: parent Arithmetic call rate `>= 60%` and parent GSM8K Easy / Python Math drop `<= 3.0 pp` vs the reused deterministic `stacked` parent on seeds `1, 2, 42`). **Tail 25** is pre-registered as primary; **tails 50, 75, 100** are secondary.

## 1. Diagnosis from W40 Traces and Prior Runs

Reading the W40 `arith-trace` replays (`/scratch/bche/cs433-arith-trace-ctx5420e483/traces/w34-stacked-*.jsonl`) and the Jed parent/tail census (`/scratch/bche/cs433-arith-trace-ctx5420e483/census/{parent,tail}.json`) alongside W20, W26, W28, W34, and W38 reveals two coupled bottlenecks:

1. **The stacked parent suppresses calculator initiation.** Across W34 stacked parents at update `1,416`, Arithmetic averages **18.2/200 (9.1%)** with **169–199/200 no-call** (mean **184.5/200 = 92.3% no-call**) and `0/25` negative-reference correct on every seed. In the Jed parent census (`gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, `256` positions), MetaMathQA supplies **24.9–25.0%** of assistant targets (~20.2M tokens, 148k rows, 100% mental arithmetic) versus **4.44%** for GSM8K (~3.6M tokens, 36k rows). On short prompts (`<=48` tokens), MetaMathQA outnumbers GSM8K **3.5:1** and continues through the `708 -> 1,416` LR warmdown to zero.
2. **The 25-update tail is an abrupt, truncated repair that loses GSM8K Easy and Python Math.** From that no-call parent, 25 updates of `gsm8k:16,mbpp:8,tinygsm:0.125` at `192` positions and constant `0.4` LR (`horizon=150`) lift Arithmetic to **89–140/200**, but leave large seed variance (**12–93/200 no-call**, **17–84/200 multiple-call/decomposition traces**) while dropping GSM8K Easy (`40.8% -> 38.6%`) and Python Math (`68.8% -> 67.3%`). At `192` positions, **35.2%** of tail GSM8K rows and **69.2%** of tail TinyGSM rows are truncated before `<|assistant_end|>`, and `64.3%` (`4,567/7,100`) of catalog GSM8K rows have `>= 3` tool calls.
3. **Why prior fixes failed:** W20 (`+8` short GSM8K) and W26 (`+2,048` narrow subtraction/compound GSM8K at `192` pos and constant `0.4` LR) over-repeated narrow subsets and collapsed multiplication and GSM8K Easy. Longer tails (`50, 75, 100`) on `tinygsm:0.125` and `horizon=150` starve code supervision at high LR (`41.80% -> 39.31% -> 37.72% -> 38.14%` on W34; `41.11% -> 40.11% -> 38.60% -> 39.72%` on W38/W42 deterministic `stacked`).

## 2. Arms, Exact Flags, and Hypotheses

All newly trained stages run from frozen W2 `d14:4737` (or reused deterministic W38/W42 `parent:1416`) under strict deterministic SFT (`adapter.py` matching W27), `98,304` positions/update (`6,144` positions/microbatch), fresh tail optimizer (`--load-optimizer 0 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02`). Exact flags are in [`run.sh`](run.sh) and [`report.py`](report.py).

| Arm | Stage | Source / Parent | Seq × Micro / Batch | Updates / Horizon | LR frac / Warmdown | Mixture | Paired Control & Hypothesis |
|---|---|---|---|---:|---:|---|---|
| **`tail_clean_stacked`** | Parent | Reused W38/W42 `stacked` (read-only) | `256 × 24 / 384` | `1,416 / 1,416` | `0.8 / 0.5` | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | **Control:** W38/W42 det. `stacked` (`41.11%` 6-seed t25). |
| | Tail | `sft:parent:1416` (`tail_select.py`) | `256 × 24 / 384` | `100 / 100` (eval `25,50,75,100`) | `0.4 / 0.5` | `gsm8k:12,mbpp:8,tinygsm:0.25` + `gsm8k_short12:32` | Raising tail seq `192->256` (`88.6%` GSM8K complete, `100%` short12, `66.4%` TinyGSM), adding `2,202` unchanged 1–2-call rows (`19.5%` targets), `tinygsm:0.25` (`44.9%`), and `horizon=100` warmdown fixes multi-call overshoot and stops GSM8K/Python Math loss across `25–100`. |
| **`tail_clean_stack512`** | Parent | Reused W38/W42 `stack512` (read-only, W38 `parent_rows.py`) | `512 × 12 / 192` | `1,416 / 2,220` | `0.8 / 0.5` | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | **Control:** W38/W42 det. `stack512` (`42.80%` 6-seed t25). |
| | Tail | `sft:parent:1416` (`tail_select.py`) | `256 × 24 / 384` | `100 / 100` (eval `25,50,75,100`) | `0.4 / 0.5` | `gsm8k:12,mbpp:8,tinygsm:0.25` + `gsm8k_short12:32` | Tests whether `tail_clean` stacks orthogonally on the strongest whole-row `512`-pos parent by eliminating the `192`-pos tail truncation and code starvation. |
| **`parent_curric`** | Parent 1a | `base:d14:4737` | `256 × 24 / 384` | `1,062 / 1,416` | `0.8 / 0.5` | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | **Control:** W38/W42 det. `stacked`. |
| | Parent 1b | `sft:parent1:1062` (`--load-optimizer 1`) | `256 × 24 / 384` | `354 / 354` | `0.4 / 1.0` | `gsm8k:24,mbpp:4,tinygsm:1` | Preserves MetaMathQA diversity during high-LR Phase 1a (`0.8->0.4`), then switches to MetaMathQA-free calculator mix (`27.5%` GSM8K, `72.3%` TinyGSM) during warmdown (`0.4->0`) to install tool call initiation without GSM8K saturation (`~10.6` passes total). |
| | Tail | `sft:parent:1416` (`w5-trainer.py`) | `192 × 32 / 512` | `100 / 150` (eval `25,50,75,100`) | `0.4 / 0.5` | `gsm8k:16,mbpp:8,tinygsm:0.125` | Explicit `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02` passed in Parent 1b. |

## 3. Predictions and Automatic Gate Criteria

| Arm | Predicted subset deltas vs paired control at Tail 25 (pp) | Reasoning | Gate / Kill Rule (evaluated automatically on seeds `1, 2, 42`) |
|---|---|---|---|
| **`tail_clean_stacked`** | Arithmetic **+5 to +10**, GSM8K Easy **+1 to +3**, Python Math **+1 to +2**, MBPP **+0.5 to +1.5**; overall **+2.0 to +4.0 pp** (and preserved at tails `50–100`) | `gsm8k_short12` reduces `mu` decompositions, `256` seq raises copy/code completeness, `tinygsm:0.25` + `horizon=100` prevents late-tail Python Math / GSM8K Easy degradation. | Extend to seeds `3, 4, 5` iff paired 3-seed mean delta vs `control_stacked` at **tail 25 or tail 75** is `>= +1.0 pp`. |
| **`tail_clean_stack512`** | Arithmetic **+4 to +8**, GSM8K Easy **+1 to +2**, Python Math **+1 to +2**, MBPP **+0.5 to +1.5**; overall **+1.5 to +3.5 pp** | `stack512` already recovers higher parent word-problem reasoning (`39.8%` GSM8K Easy vs `38.7%`); removing `192`-pos tail truncation and restoring `tinygsm` adds cleanly on top. | Extend to seeds `3, 4, 5` iff paired 3-seed mean delta vs `control_stack512` at **tail 25 or tail 75** is `>= +1.0 pp`. |
| **`parent_curric`** | Arithmetic **+10 to +18**, GSM8K Easy **+1 to +3**, Python Math **+0 to +2**, MBPP **±0.5**; overall **+3.0 to +5.5 pp** | Replacing MetaMathQA with GSM8K during parent warmdown converts the `92%` no-call prior into reliable calculator invocation while keeping Phase 1a word-problem breadth. | Extend to seeds `3, 4, 5` iff **(a)** paired 3-seed mean delta vs `control_stacked` at **tail 25 or tail 75** is `>= +1.0 pp` **AND (b)** parent (`1,416`) achieves Arithmetic call rate `>= 60%` (`>=120/200`) with GSM8K Easy and Python Math drops `<= 3.0 pp` vs the reused `stacked` parent on seeds `1, 2, 42`. |

## 4. Strict FLOP Ledger Per Arm

Model `d14` (`n_layer=14, n_head=7, n_kv_head=7, n_embd=896, sequence_len=1024, vocab_size=32768, window_pattern=L`) charges **1,139,543,640 FLOPs/position** (`GPT.estimate_flops()` on `meta` device), **524,288** positions/update in pretraining (`2,830,116,177,932,451,840` FLOPs at `4,737` W2 updates), and **98,304** positions/update in SFT (`112,021,697,986,560` FLOPs/update).

All 12 reused `stacked` and `stack512` parents were verified from their on-disk `meta_001416.json` ledgers to have stopped at **`1,416` parent updates** (`139,198,464` SFT parent positions, `158,622,724,348,968,960` SFT parent FLOPs), matching `parent_curric` (`1,062 + 354 = 1,416` parent updates) identically despite `stack512` using a `2,220` LR horizon (`1,416/2,220`). Zero RL and zero selection FLOPs.

| Arm | Stage (Parent horizon) | Pretrain updates + FLOPs | Parent updates + FLOPs | Cumulative Parent FLOPs | Tail 25 (PRIMARY) Total FLOPs | Tail 50 Total FLOPs | Tail 75 Total FLOPs | Tail 100 Total FLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`tail_clean_stacked`** | Reused W38/W42 `stacked` (`1,416/1,416`) + `tail_clean` | `4,737` / `2,830,116,177,932,451,840` | `1,416` / `158,622,724,348,968,960` | `2,988,738,902,281,420,800` | **`2,991,539,444,731,084,800`** (`99.718%`) | `2,994,339,987,180,748,800` (`99.811%`) | `2,997,140,529,630,412,800` (`99.905%`) | `2,999,941,072,080,076,800` (`99.998%`) |
| **`tail_clean_stack512`** | Reused W38/W42 `stack512` (`1,416/2,220`) + `tail_clean` | `4,737` / `2,830,116,177,932,451,840` | `1,416` / `158,622,724,348,968,960` | `2,988,738,902,281,420,800` | **`2,991,539,444,731,084,800`** (`99.718%`) | `2,994,339,987,180,748,800` (`99.811%`) | `2,997,140,529,630,412,800` (`99.905%`) | `2,999,941,072,080,076,800` (`99.998%`) |
| **`parent_curric`** | New `1a+1b` (`1,062+354`) + std. tail (`100/150`) | `4,737` / `2,830,116,177,932,451,840` | `1,416` / `158,622,724,348,968,960` | `2,988,738,902,281,420,800` | **`2,991,539,444,731,084,800`** (`99.718%`) | `2,994,339,987,180,748,800` (`99.811%`) | `2,997,140,529,630,412,800` (`99.905%`) | `2,999,941,072,080,076,800` (`99.998%`) |

## 5. Reused Parent Provenance (Verified Read-Only Before Submission)

Every reused parent was verified against its origin `parent/rank-0.json` (`deterministic=True`, `deterministic_warn_only=False`, `math_sdp=True`, fast SDPA/FA3 disabled), its `meta_001416.json` (`step=1416`, `train_flops=2,988,738,902,281,420,800`), and locked into `$root/parents.sha256` inside `$root/source.sha256`.

| Kind | Seed | Source run directory (read-only) | Step / Horizon | `det=True` | `model_001416.pt` SHA-256 | `meta_001416.json` SHA-256 |
|---|---:|---|---:|:---:|---|---|
| `stacked` | 1 | `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs/w2-stacked-s1` | `1416 / 1416` | Yes | `ec16fd18f4dc64b5dbd7bb7847de5c951d20a8f4baf84124c989ec26c52507f2` | `e48be846023f2395d5f77a4c627bec8474a180a9298c7c19f1658b180b0bb8a5` |
| `stacked` | 2 | `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs/w2-stacked-s2` | `1416 / 1416` | Yes | `96efac75189c84d06de4e00dd9fa6b449932a850c6cc37db0d254e3d1f9e00cf` | `3f41bb97d4718f321950f7a8c6c81e1f6e371407783e6355381f54ac51175a63` |
| `stacked` | 42 | `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs/w2-stacked-s42` | `1416 / 1416` | Yes | `f9fbfe441f0cc1d3ead62f2f8ad8be8f677c1829fef1c387f61a5fe312b7ad9e` | `81c009a31de527d77106c5f04efdc3f3a139a2b8c15a69163ea18f7f61e870b4` |
| `stacked` | 3 | `/scratch/bche/cs433-stack512-confirm-w42-bfcd01/runs/stacked-s3` | `1416 / 1416` | Yes | `32f81140408a34f96ba2169ac81adff2e5b4a8284bea3bc94897ee573f231b7f` | `ca660c12ed6eae6ddf557fc91aba12721bb9d9a24282ac76f9ef91721bc7ff57` |
| `stacked` | 4 | `/scratch/bche/cs433-stack512-confirm-w42-bfcd01/runs/stacked-s4` | `1416 / 1416` | Yes | `d7c4af28e23ed1cb147a10a2d7a25a7e3238f8375023001f21fbb0053f3a003b` | `0a2c1475d2876233dbda01398cf8c48c3dcbf6473d8d1b8c9d74aa68aeb5b8cb` |
| `stacked` | 5 | `/scratch/bche/cs433-stack512-confirm-w42-bfcd01/runs/stacked-s5` | `1416 / 1416` | Yes | `dc60096eea89a84845c7e11c4a6564705019ad06fe4a64af6b025190b03de7c0` | `91ba4b5fae9999b6c8f9672c6342d3faa73e1cfb4136a32fceb91667fca75e95` |
| `stack512` | 1 | `/scratch/bche/cs433-sft-redesign-e4c296a-w38/runs/w2-stack512-s1` | `1416 / 2220` | Yes | `0bc162187234701b94f196d8f46e67f7c8bfd1d6281b26ad36b2feb764c43e83` | `4b0e98d02713e1a4f39c8c84160aafb9dc1233f800696b9271eda3f8a814a48d` |
| `stack512` | 2 | `/scratch/bche/cs433-sft-redesign-e4c296a-w38/runs/w2-stack512-s2` | `1416 / 2220` | Yes | `dc62978a04c26a691b1275848509a0500145e8035cb3e6269a9004926a8c8c9b` | `04e91f560ad4c12d9811fa9ee024c6436356697daaf608b12f96c47b821963f4` |
| `stack512` | 42 | `/scratch/bche/cs433-sft-redesign-e4c296a-w38/runs/w2-stack512-s42` | `1416 / 2220` | Yes | `fb44f1befabb83d62a0f0bdb8896a0037f140ee967d4efa412bc6ee67c901468` | `2ab7ca7b4902ef1bb9e5a009a1d5456e4b4d6935630b2cf2977cf49224eff2a8` |
| `stack512` | 3 | `/scratch/bche/cs433-stack512-confirm-w42-bfcd01/runs/stack512-s3` | `1416 / 2220` | Yes | `b75c986adc91e4d6b21ee606309fe3aee72c4d29ca17784ade311a64049c12da` | `f023b084a167e8cf75f5b1efb696118cabf7325d0ccd42d84463636cc9ef9b0f` |
| `stack512` | 4 | `/scratch/bche/cs433-stack512-confirm-w42-bfcd01/runs/stack512-s4` | `1416 / 2220` | Yes | `b46a86efaf4a864e18b53a2061bcff37a75416ba9da21e8ff5b438233cfeeea7` | `dfac2bbc0493a7f924983e676c05cca6ded38414b0f1baf86ed1c70236c79145` |
| `stack512` | 5 | `/scratch/bche/cs433-stack512-confirm-w42-bfcd01/runs/stack512-s5` | `1416 / 2220` | Yes | `b36c9d5f88c2c1050f36231a0c27ea49bc81b0312b96fc7bffb5fd17724ae18d` | `78d886ee122bbf1781b5d22cb4feec7bbf33b3dda2e6e1569a1c5cea5bb03e01` |

*(Reused `parent/rank-0.json` receipts are also sealed in `$root/parents.sha256` and verified at runtime.)*

## 6. Kuma CPU Preflight & Control Baselines

Preflight executed on Kuma login node at `/scratch/bche/cs433-tooluse-gemini-w46` (`prepare.sh` + `submit.sh --test-only` + `collect.sh`):

- **Protected files & frozen hashes:** Verified `scripts/chat_sft.py`, `combo_reference.py`, `trainer.py`, `w5-capture.py`, `w5-trainer.py`, `/scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256`, `cmp adapter.py`, `d14:4737` base (`bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`), tokenizer, and all 48 reused W38/W42 control tail evaluations.
- **Tail selection (`selection/gsm8k_short12.json`):** `2,202` unchanged GSM8K train rows (1–2 calls, `last_return == final_answer`, complete within `257` tokens), SHA-256 `47af4b17183af7ef3ff2955cc4fba52c13c869bdd64e6181136684023939e046`.
- **Exact CPU loader dry runs (`sft_data_generator_bos_bestfit`, seed 1):**

| Arm | Stage | Consumed / Pool rows | Assistant targets | `gsm8k` share (complete) | `gsm8k_short12` share (complete) | `mbpp` share (complete) | `tinygsm` share (complete) | `metamathqa` share (complete) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tail_clean_stacked` | Tail 25 | `12,794 / 234,232` | `1,363,832` | `34.30%` (`88.6%`) | `19.52%` (`100.0%`) | `1.31%` (`92.2%`) | `44.87%` (`66.4%`) | — |
| `tail_clean_stacked` | Tail 100 | `51,346 / 234,232` | `5,481,317` | `34.20%` (`88.7%`) | `19.59%` (`100.0%`) | `1.32%` (`88.9%`) | `44.89%` (`65.8%`) | — |
| `tail_clean_stack512` | Tail 25 | `12,794 / 234,232` | `1,363,832` | `34.30%` (`88.6%`) | `19.52%` (`100.0%`) | `1.31%` (`92.2%`) | `44.87%` (`66.4%`) | — |
| `tail_clean_stack512` | Tail 100 | `51,346 / 234,232` | `5,481,317` | `34.20%` (`88.7%`) | `19.59%` (`100.0%`) | `1.32%` (`88.9%`) | `44.89%` (`65.8%`) | — |
| `parent_curric` | Parent 1a | `427,004 / 897,145` | `60,701,268` | `4.41%` (`88.7%`) | — | `0.51%` (`89.3%`) | `70.13%` (`65.7%`) | `24.95%` (`69.0%`) |
| `parent_curric` | Parent 1b | `148,753 / 472,184` | `19,475,455` | `27.45%` (`88.7%`) | — | `0.25%` (`90.9%`) | `72.29%` (`65.9%`) | `0.00%` |
| `parent_curric` | Tail 25 | `13,255 / 154,668` | `1,259,259` | `67.41%` (`64.8%`) | — | `1.83%` (`80.1%`) | `30.76%` (`30.8%`) | — |
| `parent_curric` | Tail 100 | `53,076 / 154,668` | `5,014,935` | `68.15%` (`65.3%`) | — | `1.93%` (`79.6%`) | `29.91%` (`30.0%`) | — |

- **Verified paired control baselines (`control_stacked` and `control_stack512` from `collect.sh`):**

| Group | Control | Tail | Mean | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arith calls / 200 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6-seed (`1,2,42,3,4,5`) | `control_stacked` | **25** | **41.11%** | 2.51 | 53.50% | 38.66% | 67.33% | 4.95% | 132.5 |
| 6-seed (`1,2,42,3,4,5`) | `control_stacked` | 50 | 40.11% | 3.28 | 55.00% | 38.44% | 62.42% | 4.58% | 150.2 |
| 6-seed (`1,2,42,3,4,5`) | `control_stacked` | 75 | 38.60% | 5.23 | 50.17% | 36.05% | 64.50% | 3.66% | 133.3 |
| 6-seed (`1,2,42,3,4,5`) | `control_stacked` | 100 | 39.72% | 3.35 | 53.08% | 36.51% | 65.08% | 4.21% | 143.7 |
| 6-seed (`1,2,42,3,4,5`) | `control_stack512` | **25** | **42.80%** | 2.64 | 62.42% | 39.80% | 66.42% | 2.56% | 158.0 |
| 6-seed (`1,2,42,3,4,5`) | `control_stack512` | 50 | 41.51% | 2.97 | 61.50% | 37.87% | 63.75% | 2.93% | 158.5 |
| 6-seed (`1,2,42,3,4,5`) | `control_stack512` | 75 | 41.69% | 3.07 | 60.42% | 37.41% | 66.00% | 2.93% | 159.3 |
| 6-seed (`1,2,42,3,4,5`) | `control_stack512` | 100 | 42.18% | 2.37 | 61.08% | 38.32% | 64.75% | 4.58% | 165.3 |
| 3-seed (`1,2,42`) | `control_stacked` | **25** | **42.01%** | 3.01 | 58.00% | 36.73% | 68.17% | 5.13% | 134.3 |
| 3-seed (`1,2,42`) | `control_stacked` | 75 | 40.20% | 7.43 | 55.67% | 36.05% | 64.67% | 4.40% | 140.3 |
| 3-seed (`1,2,42`) | `control_stack512` | **25** | **43.39%** | 3.69 | 57.67% | 41.95% | 71.00% | 2.93% | 146.7 |
| 3-seed (`1,2,42`) | `control_stack512` | 75 | 41.56% | 3.94 | 54.67% | 40.59% | 67.33% | 3.66% | 152.0 |

## 7. Submitted Jobs and Results (Pending)

- **Scratch root:** `/scratch/bche/cs433-tooluse-gemini-w46`
- **Slurm jobs (`-A cs-433 --qos=academic -p l40s`):**
  - **Screen (`seeds 1, 2, 42`, `--array=0-8%6`):** `5259781` (`w46-screen`, `-t 01:40:00`)
  - **Gate (`--dependency=afterok:5259781 --kill-on-invalid-dep=yes`):** `5259783` (`w46-gate`, `-t 00:05:00`)
  - **Extend (`seeds 3, 4, 5`, `--array=0-8%6 --dependency=afterok:5259783 --kill-on-invalid-dep=yes`):** `5259785` (`w46-extend`, `-t 01:40:00`)
- **Status:** Pending (initial results populate below via `collect.sh` once jobs finish).

### Collector command

```bash
ssh kuma 'bash /scratch/bche/cs433-tooluse-gemini-w46/runner/collect.sh'
```
