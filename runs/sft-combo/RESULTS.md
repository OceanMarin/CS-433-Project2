# Double pass plus calculator-tail SFT on the 6,977-update base

**Combo B at tail update 100 scored 30.28%**, the highest three-seed mean in this run, at **2.9708429556512195e18** training FLOPs. It improved on the double-pass parent by **4.56 pp** and on sl192 by **6.00 pp**. Its item interval versus the parent was **[+2.42, +6.75]** pp, and its seed interval was **[−3.87, +13.00]** pp. B at update 75 scored **28.68%** with lower seed spread, and improved on the parent in all three seeds with a seed interval of **[+1.13, +4.80]** pp.

Kuma array `5229922` completed both 100-update tails for seeds 1, 2 and 42. W7's final double-pass checkpoints at step 1,742 supplied the matched parent reference and their existing official evaluations. The other reference was the archived full-budget sl192 result at step 871 for the same seed.

## Recipe and attribution

| Arm | Tail mixture | Fresh optimizer rates (embedding, unembedding, matrix) | Tail checkpoints evaluated |
|---|---|---|---|
| A | `gsm8k:16,mbpp:8` | 0.3, 0.008, 0.02 | 50, 75, 100 |
| B | `gsm8k:16,mbpp:8,tinygsm:0.125` | 0.3, 0.008, 0.02 | 50, 75, 100 |

Each tail uses 192 positions per sequence, 32 sequences per microbatch, 16 microbatches per update, and W5's default initial learning-rate fraction of 0.8. W5 trained on a 150-update schedule and evaluated its promising checkpoint at step 100. Both tails keep that schedule and stop at 100 completed optimizer updates. They save every 25 updates. The training adapter records supervised targets actually consumed for each source, excluding the next prefetched microbatch. The prefilling estimate for Combo B is 29.8% TinyGSM targets, derived from the prior training-set token audit. [Calculator-tail reference](../sft-calculator/RESULTS.md)

The matched A–B contrast changes only the inclusion of TinyGSM and its consequent sampling mixture. The comparison against the double-pass checkpoint includes the extra training and a fresh optimizer. The comparison against sl192 includes the change in the parent SFT recipe as well. Each checkpoint is evaluated on the 638 public validation items with the unchanged official solver and default configuration.

| Checkpoint | Pretraining FLOPs | Parent SFT FLOPs | Tail SFT FLOPs | Training total FLOPs |
|---|---:|---:|---:|---:|
| Double pass | 2.830716987531854e18 | 1.3251869514871603e17 | — | 2.96323568268057e18 |
| Tail 50 | 2.830716987531854e18 | 1.3251869514871603e17 | 3.8036364853248e15 | 2.967039319165895e18 |
| Tail 75 | 2.830716987531854e18 | 1.3251869514871603e17 | 5.7054547279872e15 | 2.968941137408557e18 |
| Tail 100 | 2.830716987531854e18 | 1.3251869514871603e17 | 7.6072729706496e15 | 2.9708429556512195e18 |

The costs match the verified checkpoint ledgers. All checkpoints use zero RL and data-selection FLOPs.

## Official validation means

| Arm | Mean | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|---:|
| sl192 | 24.28% | 2.21 | 11.67% | 24.72% | 60.00% | 0.73% |
| Double-pass parent | 25.72% | 1.37 | 9.33% | 33.11% | 59.33% | 1.10% |
| W5 sl192 + calculator 100 | 29.05% | 3.31 | 33.50% | 29.48% | 52.50% | 0.73% |
| A at 50 | 27.42% | 4.07 | 19.67% | 30.16% | 59.50% | 0.37% |
| A at 75 | 20.83% | 6.02 | 17.50% | 27.66% | 38.17% | 0.00% |
| A at 100 | 20.40% | 7.69 | 16.67% | 28.57% | 36.00% | 0.37% |
| B at 50 | 28.72% | 3.98 | 25.17% | 32.43% | 55.83% | 1.47% |
| B at 75 | 28.68% | 0.73 | 25.00% | 31.29% | 57.33% | 1.10% |
| B at 100 | 30.28% | 4.57 | 30.50% | 32.20% | 57.33% | 1.10% |

Combo B at update 100 improved Arithmetic by **21.17 pp** over the double-pass parent while Python Math changed by **−2.00 pp**. At equal tail compute, B at update 100 scored **9.88 pp** above A, including **+21.33 pp** on Python Math. B passed more Arithmetic and Python Math items even though A invoked the calculator on 90.33% of Arithmetic items versus 88.50% for B. At update 100, measured TinyGSM exposure was 29.91%, 29.81% and 29.80% of consumed assistant targets for seeds 1, 2 and 42.

## Paired differences

All changes are in percentage points. The paired item interval uses 20,000 stratified bootstrap draws with the same sampled validation IDs in every paired seed and four equally weighted subsets. It conditions on the observed checkpoints. The seed interval is a paired t interval over the three seed differences, with two degrees of freedom and the validation set held fixed. The 100-update comparisons against W5 contextualize the change from an sl192 parent to a double-pass parent using matched seeds.

| Arm | Reference | Differences at seeds 1, 2, 42 | Mean change | Item 95% CI | Seed 95% CI |
|---|---|---|---:|---:|---:|
| Double-pass parent | sl192 | +4.50, +2.22, −2.39 | +1.44 | [−0.43, +3.29] | [−7.28, +10.16] |
| A at 50 | sl192 | +9.42, +2.33, −2.31 | +3.14 | [+1.21, +5.11] | [−11.53, +17.82] |
| A at 50 | Double-pass parent | +4.92, +0.11, +0.08 | +1.70 | [−0.42, +3.85] | [−5.21, +8.62] |
| A at 75 | sl192 | −8.50, −0.85, −0.98 | −3.45 | [−5.59, −1.33] | [−14.33, +7.44] |
| A at 75 | Double-pass parent | −13.00, −3.07, +1.41 | −4.89 | [−7.05, −2.70] | [−23.21, +13.44] |
| A at 100 | sl192 | −11.08, +2.20, −2.75 | −3.88 | [−5.94, −1.82] | [−20.56, +12.80] |
| A at 100 | Double-pass parent | −15.58, −0.01, −0.36 | −5.32 | [−7.42, −3.20] | [−27.40, +16.77] |
| A at 100 | W5 sl192 + calculator 100 | −15.52, −1.60, −8.83 | −8.65 | [−10.74, −6.52] | [−25.94, +8.64] |
| B at 50 | sl192 | +10.68, +3.01, −0.36 | +4.44 | [+2.29, +6.62] | [−9.60, +18.49] |
| B at 50 | Double-pass parent | +6.18, +0.80, +2.03 | +3.00 | [+0.88, +5.18] | [−4.00, +10.01] |
| B at 50 | A at 50 | +1.26, +0.68, +1.95 | +1.30 | [−0.64, +3.27] | [−0.28, +2.88] |
| B at 75 | sl192 | +6.61, +5.53, +1.07 | +4.40 | [+2.46, +6.42] | [−2.90, +11.70] |
| B at 75 | Double-pass parent | +2.11, +3.32, +3.46 | +2.96 | [+0.75, +5.17] | [+1.13, +4.80] |
| B at 75 | A at 75 | +15.11, +6.38, +2.05 | +7.85 | [+5.85, +9.85] | [−8.68, +24.38] |
| B at 100 | sl192 | +10.82, +8.93, −1.74 | +6.00 | [+3.92, +8.08] | [−10.83, +22.84] |
| B at 100 | Double-pass parent | +6.33, +6.72, +0.65 | +4.56 | [+2.42, +6.75] | [−3.87, +13.00] |
| B at 100 | A at 100 | +21.91, +6.73, +1.01 | +9.88 | [+7.87, +11.95] | [−16.94, +36.71] |
| B at 100 | W5 sl192 + calculator 100 | +6.39, +5.13, −7.82 | +1.23 | [−0.88, +3.39] | [−18.30, +20.76] |

## Late-checkpoint spread

| Tail | Seed 1 max–min (pp) | Seed 2 max–min (pp) | Seed 42 max–min (pp) | Three-seed mean trajectory max–min (pp) |
|---|---:|---:|---:|---:|
| A | 20.50 | 3.18 | 1.77 | 7.02 |
| B | 4.21 | 5.92 | 2.81 | 1.60 |

A's seed-1 score fell from 32.06% at update 50 to 11.56% at update 100. Python Math fell from 122/200 at update 50 to 7/200 at update 75 and 12/200 at update 100. B at update 75 had the smallest cross-seed score spread, with scores of 29.26%, 28.92% and 27.86%, and its gain over the parent was positive in every seed. B at update 100 had the highest mean and the highest individual checkpoint, seed 1 at 33.47%. The two later B checkpoints gave materially different seed-specific rankings.

## Per-checkpoint results and receipts

Every row below joins 638 official validation predictions to the fixed item IDs. The ledger table above gives the exact training costs by update for both arms. “Arithmetic calls” counts items with a complete calculator expression span in the raw output.

| Arm | Seed | Kuma task | Tail update | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic calls | TinyGSM targets |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | `5229922_0` | 50 | 32.0630% | 67/200 | 48/147 | 122/200 | 1/91 | 180/200 | — |
| A | 1 | `5229922_0` | 75 | 14.1429% | 49/200 | 42/147 | 7/200 | 0/91 | 175/200 | — |
| A | 1 | `5229922_0` | 100 | 11.5629% | 22/200 | 43/147 | 12/200 | 0/91 | 187/200 | — |
| A | 2 | `5229922_1` | 50 | 25.7228% | 30/200 | 41/147 | 120/200 | 0/91 | 174/200 | — |
| A | 2 | `5229922_1` | 75 | 22.5425% | 26/200 | 37/147 | 104/200 | 0/91 | 138/200 | — |
| A | 2 | `5229922_1` | 100 | 25.5978% | 51/200 | 41/147 | 98/200 | 0/91 | 171/200 | — |
| A | 42 | `5229922_2` | 50 | 24.4830% | 21/200 | 44/147 | 115/200 | 0/91 | 76/200 | — |
| A | 42 | `5229922_2` | 75 | 25.8129% | 30/200 | 43/147 | 118/200 | 0/91 | 180/200 | — |
| A | 42 | `5229922_2` | 100 | 24.0426% | 27/200 | 42/147 | 106/200 | 1/91 | 184/200 | — |
| B | 1 | `5229922_3` | 50 | 33.3232% | 82/200 | 51/147 | 113/200 | 1/91 | 182/200 | 30.05% |
| B | 1 | `5229922_3` | 75 | 29.2577% | 55/200 | 44/147 | 117/200 | 1/91 | 153/200 | 29.93% |
| B | 1 | `5229922_3` | 100 | 33.4685% | 74/200 | 52/147 | 123/200 | 0/91 | 173/200 | 29.91% |
| B | 2 | `5229922_4` | 50 | 26.4074% | 34/200 | 44/147 | 113/200 | 2/91 | 132/200 | 29.72% |
| B | 2 | `5229922_4` | 75 | 28.9235% | 53/200 | 51/147 | 109/200 | 0/91 | 171/200 | 29.81% |
| B | 2 | `5229922_4` | 100 | 32.3275% | 80/200 | 45/147 | 113/200 | 2/91 | 183/200 | 29.81% |
| B | 42 | `5229922_5` | 50 | 26.4380% | 35/200 | 48/147 | 109/200 | 1/91 | 169/200 | 30.29% |
| B | 42 | `5229922_5` | 75 | 27.8624% | 42/200 | 43/147 | 118/200 | 2/91 | 186/200 | 30.08% |
| B | 42 | `5229922_5` | 100 | 25.0528% | 29/200 | 45/147 | 108/200 | 1/91 | 175/200 | 29.80% |

The referenced double-pass runs are `5229699_3`, `5229699_4` and `5229699_5` in seed order 1, 2 and 42. All six tail jobs completed with exit code 0. Ledger checks match every tail to its exact parent stages and approved source fingerprints. The protected course file hashes and tokenizer files matched before submission. The complete predictions, target counts, call counts, per-checkpoint ledgers and scheduler accounting are in `/scratch/bche/cs433-sft-combo-9796ab9/` on Kuma. [W5 calculator baseline](../sft-calculator/RESULTS.md) · [Archived sl192 seed controls](../fullbudget-sl192-seeds/RESULTS.md)
