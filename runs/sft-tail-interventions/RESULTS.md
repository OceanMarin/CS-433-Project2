# W20 SFT tail interventions on the W2 d14 parent

**Verdict: none of the three tail interventions is adopted.** At tail update 75, the recipe's selected step, the control rerun averaged **40.18%** and every intervention was lower: complete MBPP ×28 **38.49%** (−1.69 pp, item 95% [−3.66, +0.24]), short GSM8K calls **37.56%** (−2.63 pp, [−4.79, −0.44]) and 256 positions **37.89%** (−2.29 pp, [−4.28, −0.30]). At update 100 the 256-position arm scored 40.38% (+2.79 pp over the control at 100, item [+0.86, +4.74], seed [−0.13, +5.72]), but it was negative at 50 and 75, and the control's own update-100 mean was 2.6 pp below its update-75 mean. That is a step-to-step swing of the size of the effect, so it is not evidence of a gain. No arm met the prospective failure-analysis gates of +5 MBPP pp or +5 Arithmetic pp.

Two findings matter for later studies. First, the **control rerun reproduced the historical final recipe within 0.7 pp at every step** (75: 40.18% vs 39.55%, item [−0.25, +1.51]), so a tail-only rerun from a fixed parent is nearly reproducible. The large gaps seen in cold rebuilds come from the base or parent, not from the tail. Second, raising MBPP to 4.2–4.5% of consumed tail targets with only complete programs left MBPP Easy at 4.0–5.9%, compared with 3.3–5.1% for the control. MBPP is not limited by tail exposure, which points to base-model code ability, the target of the pretraining studies.

Kuma array `5236388` ran all 12 tasks between 15:00 and 15:17 CET on December 8 (about 5 minutes each). [Full report](evidence/REPORT.md)

This study tests the three tail-only interventions ranked first to third in the [d14 failure analysis](../failure-analysis-d14/RESULTS.md#ranked-8-interventions). Every arm restarts from the exact W2 d14 Combo B parents `double-s{1,2,42}` at update 1,416 and repeats the final recipe tail. That tail uses a fresh optimizer with learning rates 0.3, 0.008 and 0.02, an initial LR fraction of 0.4, the 150-update schedule, a stop at update 100, and evaluation at updates 50, 75 and 100. The control is rerun in the same array because [repeated SFT runs are not bitwise reproducible](../sft-final-d14/RESULTS.md). The historical `t-s*` runs are reported as a second reference.

| Arm | Change from the final recipe tail | Mixture |
|---|---|---|
| c | None (control rerun) | `gsm8k:16,mbpp:8,tinygsm:0.125` |
| m | Keep only MBPP rows whose whole conversation fits in 193 IDs (346 of 446), raise the weight from 8 to 28 | `gsm8k:16,mbpp:28,tinygsm:0.125` |
| g | Add 8 extra passes over GSM8K rows with one or two structured calculator calls that fit completely (2,288 of 7,100), keeping the ordinary GSM8K rows | `gsm8k:16,mbpp:8,tinygsm:0.125` + `gsm8k_short ×8` |
| s | 256 positions per row, at 384 rows of 256 and 24 rows per microbatch, so 98,304 positions per update are unchanged | `gsm8k:16,mbpp:8,tinygsm:0.125` |

The selections use only properties of the built catalog training rows: the rendered length under the official tokenizer and the number of structured `python` parts. The pinned W5 seed control and the W10b consumed-target counter are unchanged. `w20-trainer.py` writes each run's selected-row count and index digest to `selection/<arm>-s<seed>.json`. On the login node, the selections returned 346/446 MBPP rows and 2,288/7,100 short GSM8K rows at 193 IDs, matching the failure-analysis census.

Training FLOPs are computed by `estimate_flops()`, which uses the model's 1,024-position configuration, so every arm has the same cost per update. The lineage totals are therefore identical to the final recipe: 2.997140529630413e18 at tail update 75 and 2.999941072080077e18 at update 100. All checkpoints are within the strict 3e18 cap.

## Reproduction

Stage this folder as `runner/` in a fresh Kuma scratch directory, run `bash runner/prepare.sh` and then `bash runner/submit.sh`. Once the array finishes, `report.py markdown <root>` verifies every ledger and evaluation receipt and prints the score and paired-difference tables. Kuma root: `/scratch/bche/cs433-sft-tail-w20-24da165`.

## Results

| Arm | Tail 50 | Tail 75 | Tail 100 | Δ vs control at 75 (item 95% CI) | MBPP share of consumed tail targets |
|---|---:|---:|---:|---|---:|
| Historical final recipe | 38.04% | 39.55% | 38.31% | −0.63 [−1.52, +0.27] | 1.9% |
| Control rerun | 38.18% | 40.18% | 37.59% | — | 1.9% |
| Complete MBPP ×28 | 39.26% | 38.49% | 39.73% | −1.69 [−3.66, +0.24] | 4.2–4.5% |
| Short GSM8K calls +8 | 39.82% | 37.56% | 36.24% | −2.63 [−4.79, −0.44] | 1.7–1.8% (short GSM8K 7.6–8.1%) |
| 256 positions | 36.28% | 37.89% | 40.38% | −2.29 [−4.28, −0.30] | 1.8% |

Means are over SFT seeds 1, 2 and 42. Subset means, per-seed rows, seed intervals and selection receipts are in the [full report](evidence/REPORT.md). All 36 evaluations are cataloged as recipes `w20-control`, `w20-mbpp28`, `w20-gsm8kshort8` and `w20-sl256` under `results/pretraining/bases/fullbudget-mixture/d14-20-40-40-s42/`.
