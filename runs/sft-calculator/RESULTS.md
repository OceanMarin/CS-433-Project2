# Calculator-focused SFT on the 6,977-update FineWeb base

**The calculator tail at 100 updates led all evaluated checkpoints by three-seed mean at 29.05%.** It gained +5.54 pp against the regular tail at the same update (paired item bootstrap 95% interval [+3.38, +7.70] pp), with gains in each seed. The highest individual checkpoint was `sft:calculator-tail-s42:100` at **32.87%**. All checkpoints stayed below the 3.0e18 training FLOP cap.

gsm16 led the planned final checkpoints with a 25.65% three-seed mean, +1.38 pp against sl192 (paired item interval [-0.46, +3.21] pp). At 150 updates the calculator tail changed the official score by -3.19 pp against the regular tail at equal compute (paired item interval [-5.35, -0.96] pp). Its seed-2 checkpoint passed 0/200 Python Math items, compared with 135/200 for the matched regular tail.

## Prompt and training comparison

Arithmetic passes a short question such as “What is 90 times 37?” through the official chat renderer. GSM8K training prompts are word problems with the same user-turn framing. Their assistant turns interleave prose, calculator expressions and calculator returns before `####` and the final number. The tokenizer supervises the expression and calculator-call boundaries. It masks the return tokens because the engine supplies them during generation. The official solver normally saves the extracted final number, so the calculator rate comes from counting the raw token spans during that same evaluation pass.

| Arm | Change from sl192 | Intermediate checkpoint |
|---|---|---|
| `gsm16` | Increase GSM8K repeats from 4 to 16. Keep all other repeats and the 1,120-update cap. | Update 800 |
| `fit192` | Retain the 4,680 of 7,100 original GSM8K train rows whose rendered assistant end fits within 193 tokens, including the final target. Keep all mixture weights, held-out membership and the cap. | Update 650 |
| `calculator-tail` | Append 150 updates on GSM8K and MBPP at 16:8 to each existing update-871 checkpoint. | Tail update 100, cumulative update 971 |
| `regular-tail` | Append the same 150 updates on the regular sl192 mixture to control for extra training and the fresh optimizer used in both tails. | Tail update 100, cumulative update 971 |
| `control` | Archive sl192 run from the same seed and base. | Update 650 |

Both whole-mixture arms use the original loader's one-pass stopping rule, so the length and weighting interventions can change the number of updates. The comparison to the regular tail fixes parent checkpoint, batch shape, seed, optimizer reset, schedule and update count. The tail comparison to sl192 uses the unextended parent at update 871 for both tail checkpoints. The selected GSM8K index SHA-256 is `ff6cb984cd6019cede3eb04fa9b9dd89e89dfff075a73696dfbc910692ad687d`. It refers to rows in the pinned catalog training split. Selection preserved the original conversations and did not read the validation suite.

## Seed-level official results

| Arm | Seed | Checkpoint | Updates | Official | Arithmetic | GSM8K easy | Python math | MBPP easy | Arithmetic calls | GSM8K calls | SFT FLOPs | Total FLOPs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gsm16 | 1 | final | 1030 | 26.3667% | 17/200 | 37/147 | 137/200 | 3/91 | 17/200 | 26/147 | 7.83549116e+16 | 2.90907190e+18 |
| gsm16 | 2 | final | 1030 | 26.7127% | 22/200 | 43/147 | 131/200 | 1/91 | 20/200 | 34/147 | 7.83549116e+16 | 2.90907190e+18 |
| gsm16 | 42 | final | 1030 | 23.8827% | 25/200 | 39/147 | 113/200 | 0/91 | 40/200 | 22/147 | 7.83549116e+16 | 2.90907190e+18 |
| fit192 | 1 | final | 853 | 22.9771% | 24/200 | 35/147 | 110/200 | 1/91 | 45/200 | 17/147 | 6.48900384e+16 | 2.89560703e+18 |
| fit192 | 2 | final | 852 | 24.5324% | 7/200 | 39/147 | 134/200 | 1/91 | 9/200 | 20/147 | 6.48139657e+16 | 2.89553095e+18 |
| fit192 | 42 | final | 853 | 25.1922% | 23/200 | 37/147 | 126/200 | 1/91 | 112/200 | 13/147 | 6.48900384e+16 | 2.89560703e+18 |
| calculator-tail | 1 | final | 1021 | 27.7025% | 62/200 | 45/147 | 94/200 | 2/91 | 141/200 | 146/147 | 7.76702570e+16 | 2.90838724e+18 |
| calculator-tail | 2 | final | 1021 | 9.7024% | 30/200 | 35/147 | 0/200 | 0/91 | 166/200 | 146/147 | 7.76702570e+16 | 2.90838724e+18 |
| calculator-tail | 42 | final | 1021 | 28.9422% | 78/200 | 37/147 | 101/200 | 1/91 | 182/200 | 142/147 | 7.76702570e+16 | 2.90838724e+18 |
| regular-tail | 1 | final | 1021 | 28.2127% | 42/200 | 43/147 | 123/200 | 1/91 | 38/200 | 18/147 | 7.76702570e+16 | 2.90838724e+18 |
| regular-tail | 2 | final | 1021 | 25.0425% | 15/200 | 37/147 | 135/200 | 0/91 | 25/200 | 23/147 | 7.76702570e+16 | 2.90838724e+18 |
| regular-tail | 42 | final | 1021 | 22.6472% | 16/200 | 36/147 | 114/200 | 1/91 | 17/200 | 23/147 | 7.76702570e+16 | 2.90838724e+18 |
| control | 1 | final | 871 | 22.6471% | 26/200 | 31/147 | 113/200 | 0/91 | 18/200 | 20/147 | 6.62593476e+16 | 2.89697634e+18 |
| control | 2 | final | 871 | 23.3929% | 11/200 | 42/147 | 119/200 | 0/91 | 32/200 | 10/147 | 6.62593476e+16 | 2.89697634e+18 |
| control | 42 | final | 871 | 26.7969% | 33/200 | 36/147 | 128/200 | 2/91 | 48/200 | 20/147 | 6.62593476e+16 | 2.89697634e+18 |
| gsm16 | 1 | mid | 800 | 24.1224% | 28/200 | 36/147 | 116/200 | 0/91 | 43/200 | 34/147 | 6.08581838e+16 | 2.89157517e+18 |
| gsm16 | 2 | mid | 800 | 20.2969% | 10/200 | 36/147 | 99/200 | 2/91 | 31/200 | 40/147 | 6.08581838e+16 | 2.89157517e+18 |
| gsm16 | 42 | mid | 800 | 26.5672% | 42/200 | 37/147 | 118/200 | 1/91 | 63/200 | 23/147 | 6.08581838e+16 | 2.89157517e+18 |
| fit192 | 1 | mid | 650 | 21.8274% | 15/200 | 35/147 | 112/200 | 0/91 | 23/200 | 12/147 | 4.94472743e+16 | 2.88016426e+18 |
| fit192 | 2 | mid | 650 | 20.8869% | 3/200 | 28/147 | 126/200 | 0/91 | 8/200 | 10/147 | 4.94472743e+16 | 2.88016426e+18 |
| fit192 | 42 | mid | 650 | 21.8070% | 25/200 | 29/147 | 110/200 | 0/91 | 59/200 | 21/147 | 4.94472743e+16 | 2.88016426e+18 |
| calculator-tail | 1 | mid | 971 | 27.0833% | 55/200 | 49/147 | 95/200 | 0/91 | 152/200 | 145/147 | 7.38666205e+16 | 2.90458361e+18 |
| calculator-tail | 2 | mid | 971 | 27.2024% | 59/200 | 35/147 | 111/200 | 0/91 | 175/200 | 144/147 | 7.38666205e+16 | 2.90458361e+18 |
| calculator-tail | 42 | mid | 971 | 32.8726% | 87/200 | 46/147 | 109/200 | 2/91 | 187/200 | 141/147 | 7.38666205e+16 | 2.90458361e+18 |
| regular-tail | 1 | mid | 971 | 23.6922% | 16/200 | 37/147 | 121/200 | 1/91 | 10/200 | 23/147 | 7.38666205e+16 | 2.90458361e+18 |
| regular-tail | 2 | mid | 971 | 23.3682% | 7/200 | 47/147 | 116/200 | 0/91 | 12/200 | 29/147 | 7.38666205e+16 | 2.90458361e+18 |
| regular-tail | 42 | mid | 971 | 23.4771% | 27/200 | 35/147 | 111/200 | 1/91 | 45/200 | 30/147 | 7.38666205e+16 | 2.90458361e+18 |
| control | 1 | mid | 650 | 20.5919% | 13/200 | 32/147 | 106/200 | 1/91 | 24/200 | 30/147 | 4.94472743e+16 | 2.88016426e+18 |
| control | 2 | mid | 650 | 19.3768% | 12/200 | 30/147 | 100/200 | 1/91 | 5/200 | 19/147 | 4.94472743e+16 | 2.88016426e+18 |
| control | 42 | mid | 650 | 19.8622% | 23/200 | 33/147 | 91/200 | 0/91 | 64/200 | 33/147 | 4.94472743e+16 | 2.88016426e+18 |

A call is a complete calculator expression span. The verified JSON also reports the number of items with tool returns and with any calculator marker. Every checkpoint inherits 2.830716987531854e18 pretraining FLOPs and has zero RL and data-selection FLOPs.

## Subset and calculator rates

| Arm | Official mean | Arithmetic | GSM8K easy | Python math | MBPP easy | Arithmetic calls | GSM8K calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| gsm16 (final) | 25.65% | 10.67% | 26.98% | 63.50% | 1.47% | 12.83% | 18.59% |
| fit192 (final) | 24.23% | 9.00% | 25.17% | 61.67% | 1.10% | 27.67% | 11.34% |
| calculator-tail (final) | 22.12% | 28.33% | 26.53% | 32.50% | 1.10% | 81.50% | 98.41% |
| regular-tail (final) | 25.30% | 12.17% | 26.30% | 62.00% | 0.73% | 13.33% | 14.51% |
| control (final) | 24.28% | 11.67% | 24.72% | 60.00% | 0.73% | 16.33% | 11.34% |
| calculator-tail (mid) | 29.05% | 33.50% | 29.48% | 52.50% | 0.73% | 85.67% | 97.51% |
| regular-tail (mid) | 23.51% | 8.33% | 26.98% | 58.00% | 0.73% | 11.17% | 18.59% |

## Seed means and paired differences

| Comparison | Arm mean | Reference mean | Arm seed SD | Deltas for seeds 1, 2, 42 | Mean delta | SD of paired seed deltas | Item bootstrap 95% interval |
|---|---:|---:|---:|---|---:|---:|---|
| gsm16-final-vs-control | 25.65% | 24.28% | 1.54 pp | +3.72, +3.32, -2.91 pp | +1.38 pp | 3.72 pp | [-0.46, +3.21] pp |
| gsm16-mid-vs-control | 23.66% | 19.94% | 3.16 pp | +3.53, +0.92, +6.70 pp | +3.72 pp | 2.90 pp | [+2.04, +5.40] pp |
| fit192-final-vs-control | 24.23% | 24.28% | 1.14 pp | +0.33, +1.14, -1.60 pp | -0.05 pp | 1.41 pp | [-1.75, +1.63] pp |
| fit192-mid-vs-control | 21.51% | 19.94% | 0.54 pp | +1.24, +1.51, +1.94 pp | +1.56 pp | 0.36 pp | [-0.11, +3.25] pp |
| calculator-tail-final-vs-control | 22.12% | 24.28% | 10.77 pp | +5.06, -13.69, +2.15 pp | -2.16 pp | 10.09 pp | [-4.26, -0.05] pp |
| calculator-tail-final-vs-regular-tail | 22.12% | 25.30% | 10.77 pp | -0.51, -15.34, +6.30 pp | -3.19 pp | 11.06 pp | [-5.35, -0.96] pp |
| calculator-tail-mid-vs-control | 29.05% | 24.28% | 3.31 pp | +4.44, +3.81, +6.08 pp | +4.77 pp | 1.17 pp | [+2.67, +6.93] pp |
| calculator-tail-mid-vs-regular-tail | 29.05% | 23.51% | 3.31 pp | +3.39, +3.83, +9.40 pp | +5.54 pp | 3.35 pp | [+3.38, +7.70] pp |
| regular-tail-final-vs-control | 25.30% | 24.28% | 2.79 pp | +5.57, +1.65, -4.15 pp | +1.02 pp | 4.89 pp | [-0.56, +2.57] pp |
| regular-tail-mid-vs-control | 23.51% | 24.28% | 0.16 pp | +1.05, -0.02, -3.32 pp | -0.77 pp | 2.28 pp | [-2.36, +0.84] pp |

The 20,000 item bootstrap draws resample problem IDs within each subset and reuse the same sampled IDs across the paired seeds, with equal weight for the four subsets. The sample SD across seeds describes observed training variation separately. Ranking by the final seed mean and finding the best individual checkpoint are descriptive comparisons over this validation suite.

## Receipts

Kuma array `5229686` ran GSM16 in tasks 0–2, Fit192 in 3–5, calculator tail in 6–8, and regular tail in 9–11. Each block uses seeds 1, 2 and 42 in order. The regular-tail tasks also re-evaluated the archived controls for calculator capture at updates 650 and 871. The official solver outputs at the final control checkpoints matched the archived outputs.

Run scripts, Slurm logs, model checkpoints, evaluator JSON, per-item predictions and call counts are under `/scratch/bche/cs433-sft-calculator-9796ab9/` on Kuma. [Job receipts](job-receipts.psv), [verified results](verified-results.json) and [output checksums](results.sha256) identify the recorded runs and outputs.


## W5b — TinyGSM retention and lower learning rate

**Preferred recipe for official score with Python Math retention: `gsm8k:16,mbpp:8`, initial LR fraction 0.4, and the 150-update LR horizon.** It had the highest late-checkpoint average among the screened recipes. The three-seed official means were **31.20%, 27.98%, and 29.69%** at updates 100, 125, and 150, averaging **29.62%**. Python Math stayed between **58.83% and 61.00%**. At the preexisting update-100 comparison, the score gained +2.15 pp against the original calculator tail (paired item bootstrap 95% interval [+0.18, +4.13] pp).

The **tiny17** recipe was selected for the horizon sweep by averaging the screen's three-seed means at updates 100, 125, and 150 among the two TinyGSM mixtures. In the 200-update sweep it peaked at update 200 with **29.57%**, versus 29.05% for the original 100-update calculator tail (+0.51 pp, paired item 95% interval [-1.47, +2.50] pp). From updates 100 through 200, its checkpoint means averaged **28.36%** and ranged from **27.57% to 29.57%**. Those points share the same training trajectory within each seed.

Of the original update-100 calculator tail's 314 arithmetic failures with a completed call, 227 had no correct tool return and 71 selected a later wrong tool return after obtaining the correct value. The three screened alternatives each selected a later wrong return more often at matched update 100. Lower LR and TinyGSM 17% reduced failures where the calculator never returned the correct value.

Each screen run started from the corresponding sl192 update-871 checkpoint and used the W5 tail's 150-update LR horizon, fresh optimizer, 192-token context, and 98,304 positions per update. The two mixture arms added the first 8% or 17% of the original TinyGSM training split to `gsm8k:16,mbpp:8`. They represented **21.37%** and **36.61%** of supervised mask positions in the full rendered mixtures, before packing and the update cap. The LR arm used the same GSM8K+MBPP mixture and reduced the initial LR fraction from 0.8 to 0.4.

The sweep used a fresh run from the same parent with a 200-update LR horizon. The schedule starts warmdown halfway through its horizon, at update 75 in the screen or 100 in the sweep. The screen comparisons at update 100 match both update count and LR horizon. The sweep comparisons use the archived 150-update references, so horizon and mixture can both contribute to the differences.

### Late-checkpoint spread in the 150-update screen

| Recipe | Mean across 100, 125, 150 | Min | Max |
|---|---:|---:|---:|
| tiny08 | 26.57% | 25.40% | 27.62% |
| tiny17 | 29.16% | 27.61% | 30.45% |
| lower-lr | 29.62% | 27.98% | 31.20% |

### Official validation by checkpoint

The score and each subset accuracy are means over seeds 1, 2, and 42. Calls are the proportion of math items with at least one complete calculator call. The ledger reports cumulative SFT FLOPs including the initial 871 updates.

| Checkpoint | Official by seed | Mean | Seed SD | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic calls | GSM8K calls | SFT FLOPs | Total FLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| screen-tiny08-100 | 27.57% / 22.34% / 26.28% | 25.40% | 2.72 pp | 19.33% | 25.62% | 55.17% | 1.47% | 80.67% | 95.46% | 7.38666205e+16 | 2.90458361e+18 |
| screen-tiny08-125 | 27.37% / 26.16% / 26.57% | 26.70% | 0.62 pp | 22.17% | 25.17% | 58.00% | 1.47% | 90.67% | 97.73% | 7.57684388e+16 | 2.90648543e+18 |
| screen-tiny08-150 | 29.38% / 23.96% / 29.51% | 27.62% | 3.17 pp | 19.00% | 30.84% | 59.17% | 1.47% | 89.67% | 98.19% | 7.76702570e+16 | 2.90838724e+18 |
| screen-tiny17-100 | 29.42% / 31.94% / 29.99% | 30.45% | 1.32 pp | 33.17% | 29.93% | 58.33% | 0.37% | 80.50% | 97.05% | 7.38666205e+16 | 2.90458361e+18 |
| screen-tiny17-125 | 29.23% / 25.90% / 27.69% | 27.61% | 1.67 pp | 22.83% | 28.80% | 57.33% | 1.47% | 88.67% | 95.69% | 7.57684388e+16 | 2.90648543e+18 |
| screen-tiny17-150 | 30.38% / 29.11% / 28.81% | 29.43% | 0.83 pp | 23.67% | 33.11% | 59.50% | 1.47% | 87.83% | 96.83% | 7.76702570e+16 | 2.90838724e+18 |
| screen-lower-lr-100 | 34.76% / 31.11% / 27.75% | 31.20% | 3.51 pp | 32.33% | 30.39% | 61.00% | 1.10% | 81.50% | 94.10% | 7.38666205e+16 | 2.90458361e+18 |
| screen-lower-lr-125 | 32.00% / 22.48% / 29.44% | 27.98% | 4.93 pp | 24.17% | 27.44% | 58.83% | 1.47% | 75.67% | 94.33% | 7.57684388e+16 | 2.90648543e+18 |
| screen-lower-lr-150 | 33.20% / 27.54% / 28.32% | 29.69% | 3.07 pp | 30.17% | 28.34% | 59.50% | 0.73% | 76.17% | 93.65% | 7.76702570e+16 | 2.90838724e+18 |
| calculator-tail-100 | 27.08% / 27.20% / 32.87% | 29.05% | 3.31 pp | 33.50% | 29.48% | 52.50% | 0.73% | 85.67% | 97.51% | 7.38666205e+16 | 2.90458361e+18 |
| calculator-tail-150 | 27.70% / 9.70% / 28.94% | 22.12% | 10.77 pp | 28.33% | 26.53% | 32.50% | 1.10% | 81.50% | 98.41% | 7.76702570e+16 | 2.90838724e+18 |
| regular-tail-100 | 23.69% / 23.37% / 23.48% | 23.51% | 0.16 pp | 8.33% | 26.98% | 58.00% | 0.73% | 11.17% | 18.59% | 7.38666205e+16 | 2.90458361e+18 |
| regular-tail-150 | 28.21% / 25.04% / 22.65% | 25.30% | 2.79 pp | 12.17% | 26.30% | 62.00% | 0.73% | 13.33% | 14.51% | 7.76702570e+16 | 2.90838724e+18 |
| sweep-tiny17-25 | 31.80% / 23.09% / 30.77% | 28.55% | 4.76 pp | 27.83% | 30.84% | 55.17% | 0.37% | 65.33% | 90.25% | 6.81611658e+16 | 2.89887815e+18 |
| sweep-tiny17-50 | 31.95% / 25.32% / 27.96% | 28.41% | 3.34 pp | 24.67% | 29.71% | 58.17% | 1.10% | 75.67% | 93.65% | 7.00629841e+16 | 2.90077997e+18 |
| sweep-tiny17-75 | 25.18% / 30.42% / 26.22% | 27.27% | 2.78 pp | 26.00% | 26.53% | 55.83% | 0.73% | 78.33% | 97.05% | 7.19648023e+16 | 2.90268179e+18 |
| sweep-tiny17-100 | 27.85% / 30.11% / 29.02% | 28.99% | 1.13 pp | 30.00% | 28.80% | 57.17% | 0.00% | 80.50% | 95.69% | 7.38666205e+16 | 2.90458361e+18 |
| sweep-tiny17-125 | 27.42% / 27.90% / 28.16% | 27.83% | 0.38 pp | 29.00% | 28.57% | 53.00% | 0.73% | 88.33% | 97.51% | 7.57684388e+16 | 2.90648543e+18 |
| sweep-tiny17-150 | 29.69% / 27.50% / 26.34% | 27.84% | 1.70 pp | 23.50% | 29.93% | 56.83% | 1.10% | 87.83% | 98.87% | 7.76702570e+16 | 2.90838724e+18 |
| sweep-tiny17-175 | 29.97% / 26.53% / 26.21% | 27.57% | 2.08 pp | 22.33% | 29.02% | 57.83% | 1.10% | 84.17% | 98.87% | 7.95720753e+16 | 2.91028906e+18 |
| sweep-tiny17-200 | 29.28% / 30.75% / 28.67% | 29.57% | 1.07 pp | 28.83% | 28.80% | 59.17% | 1.47% | 89.83% | 97.05% | 8.14738935e+16 | 2.91219088e+18 |

### Arithmetic failures with completed calls

Counts pool 600 arithmetic evaluations per row. A later return was marked as selected when an earlier return matched the reference, the final calculator return did not, and the extracted answer matched that final return. The other columns separate call failures where no tool return matched the reference from failures where the correct return was lost through other behavior.

| Checkpoint | Failures with calls | Later wrong return selected | No correct return | Correct return lost otherwise |
|---|---:|---:|---:|---:|
| screen-tiny08-100 | 369 | 111 | 234 | 24 |
| screen-tiny08-125 | 412 | 159 | 223 | 30 |
| screen-tiny08-150 | 427 | 139 | 254 | 34 |
| screen-tiny17-100 | 287 | 93 | 177 | 17 |
| screen-tiny17-125 | 395 | 130 | 240 | 25 |
| screen-tiny17-150 | 386 | 138 | 223 | 25 |
| screen-lower-lr-100 | 300 | 101 | 171 | 28 |
| screen-lower-lr-125 | 314 | 119 | 165 | 30 |
| screen-lower-lr-150 | 283 | 95 | 160 | 28 |
| calculator-tail-100 | 314 | 71 | 227 | 16 |
| calculator-tail-150 | 320 | 116 | 172 | 32 |
| regular-tail-100 | 33 | 11 | 18 | 4 |
| regular-tail-150 | 28 | 13 | 15 | 0 |
| sweep-tiny17-25 | 229 | 63 | 148 | 18 |
| sweep-tiny17-50 | 309 | 78 | 221 | 10 |
| sweep-tiny17-75 | 317 | 84 | 214 | 19 |
| sweep-tiny17-100 | 306 | 93 | 204 | 9 |
| sweep-tiny17-125 | 356 | 97 | 224 | 35 |
| sweep-tiny17-150 | 387 | 142 | 225 | 20 |
| sweep-tiny17-175 | 372 | 120 | 232 | 20 |
| sweep-tiny17-200 | 368 | 130 | 224 | 14 |

### Paired validation differences

Item bootstrap draws resample each of the four official subsets independently and pair the same sampled item IDs across seeds. The paired seed SD describes variation across training seeds.

| Comparison | Delta | Deltas by seed | Paired seed SD | Item bootstrap 95% interval |
|---|---:|---|---:|---|
| screen-tiny08-100-vs-calculator-tail-100 | -3.66 pp | +0.48 / -4.86 / -6.59 pp | 3.69 pp | [-5.73, -1.63] pp |
| screen-tiny08-100-vs-regular-tail-100 | +1.88 pp | +3.87 / -1.03 / +2.81 pp | 2.58 pp | [-0.12, +3.90] pp |
| screen-tiny08-125-vs-calculator-tail-100 | -2.35 pp | +0.29 / -1.05 / -6.30 pp | 3.48 pp | [-4.39, -0.34] pp |
| screen-tiny08-125-vs-regular-tail-100 | +3.19 pp | +3.68 / +2.79 / +3.09 pp | 0.45 pp | [+1.16, +5.23] pp |
| screen-tiny08-150-vs-calculator-tail-100 | -1.44 pp | +2.30 / -3.24 / -3.36 pp | 3.23 pp | [-3.54, +0.67] pp |
| screen-tiny08-150-vs-calculator-tail-150 | +5.50 pp | +1.68 / +14.26 / +0.57 pp | 7.61 pp | [+3.57, +7.46] pp |
| screen-tiny08-150-vs-regular-tail-100 | +4.11 pp | +5.69 / +0.59 / +6.03 pp | 3.05 pp | [+2.09, +6.16] pp |
| screen-tiny08-150-vs-regular-tail-150 | +2.32 pp | +1.17 / -1.08 / +6.86 pp | 4.09 pp | [+0.35, +4.24] pp |
| screen-tiny17-100-vs-calculator-tail-100 | +1.40 pp | +2.33 / +4.74 / -2.88 pp | 3.89 pp | [-0.67, +3.48] pp |
| screen-tiny17-100-vs-regular-tail-100 | +6.94 pp | +5.73 / +8.57 / +6.52 pp | 1.47 pp | [+4.80, +9.08] pp |
| screen-tiny17-125-vs-calculator-tail-100 | -1.45 pp | +2.15 / -1.31 / -5.18 pp | 3.67 pp | [-3.48, +0.59] pp |
| screen-tiny17-125-vs-regular-tail-100 | +4.09 pp | +5.54 / +2.53 / +4.22 pp | 1.51 pp | [+1.99, +6.21] pp |
| screen-tiny17-150-vs-calculator-tail-100 | +0.38 pp | +3.30 / +1.91 / -4.06 pp | 3.91 pp | [-1.59, +2.32] pp |
| screen-tiny17-150-vs-calculator-tail-150 | +7.32 pp | +2.68 / +19.41 / -0.13 pp | 10.56 pp | [+5.37, +9.30] pp |
| screen-tiny17-150-vs-regular-tail-100 | +5.92 pp | +6.69 / +5.74 / +5.34 pp | 0.69 pp | [+3.85, +8.09] pp |
| screen-tiny17-150-vs-regular-tail-150 | +4.13 pp | +2.17 / +4.07 / +6.17 pp | 2.00 pp | [+2.01, +6.25] pp |
| screen-lower-lr-100-vs-calculator-tail-100 | +2.15 pp | +7.67 / +3.91 / -5.13 pp | 6.58 pp | [+0.18, +4.13] pp |
| screen-lower-lr-100-vs-regular-tail-100 | +7.69 pp | +11.07 / +7.74 / +4.27 pp | 3.40 pp | [+5.66, +9.78] pp |
| screen-lower-lr-125-vs-calculator-tail-100 | -1.08 pp | +4.92 / -4.72 / -3.43 pp | 5.23 pp | [-3.09, +0.92] pp |
| screen-lower-lr-125-vs-regular-tail-100 | +4.46 pp | +8.31 / -0.89 / +5.97 pp | 4.78 pp | [+2.49, +6.47] pp |
| screen-lower-lr-150-vs-calculator-tail-100 | +0.63 pp | +6.11 / +0.34 / -4.56 pp | 5.34 pp | [-1.42, +2.66] pp |
| screen-lower-lr-150-vs-calculator-tail-150 | +7.57 pp | +5.50 / +17.84 / -0.63 pp | 9.41 pp | [+5.55, +9.61] pp |
| screen-lower-lr-150-vs-regular-tail-100 | +6.17 pp | +9.51 / +4.17 / +4.84 pp | 2.91 pp | [+4.10, +8.28] pp |
| screen-lower-lr-150-vs-regular-tail-150 | +4.39 pp | +4.99 / +2.50 / +5.67 pp | 1.67 pp | [+2.30, +6.48] pp |
| sweep-tiny17-25-vs-calculator-tail-100 | -0.50 pp | +4.72 / -4.11 / -2.10 pp | 4.63 pp | [-2.43, +1.40] pp |
| sweep-tiny17-25-vs-regular-tail-100 | +5.04 pp | +8.11 / -0.28 / +7.29 pp | 4.62 pp | [+3.09, +7.00] pp |
| sweep-tiny17-50-vs-calculator-tail-100 | -0.64 pp | +4.86 / -1.89 / -4.91 pp | 5.00 pp | [-2.70, +1.43] pp |
| sweep-tiny17-50-vs-regular-tail-100 | +4.90 pp | +8.26 / +1.95 / +4.49 pp | 3.17 pp | [+2.82, +7.01] pp |
| sweep-tiny17-75-vs-calculator-tail-100 | -1.78 pp | -1.91 / +3.22 / -6.65 pp | 4.94 pp | [-3.76, +0.21] pp |
| sweep-tiny17-75-vs-regular-tail-100 | +3.76 pp | +1.49 / +7.05 / +2.75 pp | 2.92 pp | [+1.71, +5.86] pp |
| sweep-tiny17-100-vs-calculator-tail-100 | -0.06 pp | +0.76 / +2.91 / -3.85 pp | 3.46 pp | [-2.14, +2.04] pp |
| sweep-tiny17-100-vs-regular-tail-100 | +5.48 pp | +4.16 / +6.74 / +5.54 pp | 1.29 pp | [+3.27, +7.68] pp |
| sweep-tiny17-125-vs-calculator-tail-100 | -1.23 pp | +0.33 / +0.70 / -4.72 pp | 3.03 pp | [-3.38, +0.93] pp |
| sweep-tiny17-125-vs-regular-tail-100 | +4.31 pp | +3.73 / +4.53 / +4.68 pp | 0.51 pp | [+2.11, +6.58] pp |
| sweep-tiny17-150-vs-calculator-tail-100 | -1.21 pp | +2.60 / +0.30 / -6.53 pp | 4.75 pp | [-3.27, +0.88] pp |
| sweep-tiny17-150-vs-regular-tail-100 | +4.33 pp | +6.00 / +4.13 / +2.86 pp | 1.58 pp | [+2.23, +6.45] pp |
| sweep-tiny17-175-vs-calculator-tail-100 | -1.48 pp | +2.89 / -0.67 / -6.66 pp | 4.83 pp | [-3.47, +0.52] pp |
| sweep-tiny17-175-vs-regular-tail-100 | +4.06 pp | +6.28 / +3.16 / +2.74 pp | 1.93 pp | [+2.06, +6.06] pp |
| sweep-tiny17-200-vs-calculator-tail-100 | +0.51 pp | +2.19 / +3.55 / -4.20 pp | 4.14 pp | [-1.47, +2.50] pp |
| sweep-tiny17-200-vs-regular-tail-100 | +6.05 pp | +5.59 / +7.38 / +5.19 pp | 1.16 pp | [+4.12, +8.03] pp |

Kuma arrays `5229893` and `5229939` recorded all runs under `/scratch/bche/cs433-sft-calculator-followup-9796ab9`. Per-seed subset counts, FLOPs and diagnostics are in [verified-results.json](followup/verified-results.json). The [screen](followup/screen-receipts.psv) and [sweep](followup/sweep-receipts.psv) receipts identify the training and evaluation jobs. Each control's re-evaluated outputs matched the corresponding archived W5 outputs.

