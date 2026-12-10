# W52 split2 soup variants

**W52 complete.** The three `split2-t50` soups averaged **48.25%** (SD **3.38 pp**), up **0.49 pp** over W41b (paired item 95% interval **−1.64 to +2.68 pp**). The first two soups averaged 50.19%. The third scored 44.37% and reduced the estimated gain. Arithmetic improved by 5.67 pp across all three soups. The frozen W41b split2 reference scored 48.88%, 47.28% and 47.11%, for a 47.76% mean and 0.97 pp sample SD.

## Design and exact compute

| Arm | Parent updates / horizon, each | Tails | SFT updates charged | Total FLOPs |
|---|---:|---|---:|---:|
| parentsoup | 745 / 1,168 | One 25-update tail from the equal parent average | 1,515 | 2,999,829,050,382,090,240 |
| split2x2 | 708 / 1,110 | Two independently seeded 25-update tails per parent, then equal average of all four | 1,516 | 2,999,941,072,080,076,800 |
| hetero | 733 / 1,149 | One 25-update tail per parent, then equal average | 1,516 | 2,999,941,072,080,076,800 |
| split2-t50 | 708 / 1,110 | One 50-update tail per parent, then equal average | 1,516 | 2,999,941,072,080,076,800 |

The shared W2 d14 base at update 4,737 costs exactly 2,830,116,177,932,451,840 FLOPs. Each SFT update costs 112,021,697,986,560 FLOPs. The checkpoint ledger counts W2 once and deduplicates reused parent stages by UID. The pre-tail parent average has 1,490 charged SFT updates and 2,997,028,507,932,426,240 total FLOPs. The evaluator scores that checkpoint before training the tail.

Parents use the W41b strict W27/W38 adapter, 512-position whole rows, batch 192, microbatch 12, initial LR fraction 0.8 and `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. Parent horizons follow W41b's proportional rule, round(2,220 × parent updates / 1,416). The second hetero parent adds `magicoder:5` using W44's frozen catalog data. Tails use 192 positions, batch 512, microbatch 32, `gsm8k:16,mbpp:8,tinygsm:0.125`, a 150-update horizon, initial LR fraction 0.4 and embedding, unembedding and matrix learning rates of 0.3, 0.008 and 0.02. Every training stage starts with a fresh optimizer.

The first two seeds of each block train the parents. Subsequent seeds drive the tails in the listed order, with the two tails from parent 1 preceding those from parent 2 in split2x2.

| Arm | Replicate 1 seeds | Replicate 2 seeds | Replicate 3 seeds |
|---|---|---|---|
| parentsoup | 52101–52103 | 52201–52203 | 52301–52303 |
| split2x2 | 52111–52116 | 52211–52216 | 52311–52316 |
| hetero | 52121–52124 | 52221–52224 | 52321–52324 |
| split2-t50 | 52131–52134 | 52231–52234 | 52331–52334 |

The parent-only receipt measures how much performance is present before the shared tail. Multiple tails per parent test whether averaging across tail data orders helps at a fixed budget. The hetero arm tests whether the code-heavy lineage improves MBPP Easy while preserving the math subsets. The 50-update variant spends more of the same update budget on tail adaptation.

The official 638-item final score is the primary endpoint. The collector reports per-soup and per-subset scores, arm means, sample SD, Python Math scores below 55%, and 95% intervals from 20,000 paired item resamples stratified by the four equally weighted subsets. A descriptive 95% independent-seed interval enumerates all bootstrap draws within each arm and the reference and uses the 2.5th and 97.5th percentiles of their mean differences. The W52 seed blocks are disjoint from the archived W41b and W51 panels. Third-replicate results are conditional on passing the screen.

## Kuma and reproduction

Scratch root `/scratch/bche/cs433-weight-averaging-0d48585-w52`. Scored final checkpoints and metadata are hard-linked into `/scratch/bche/results/checkpoints/sft/weight-averaging-w52/<tag>/` with ingredient provenance and `SHA256SUMS`.

| Job | Work | Final verified state |
|---|---|---|
| `5264420_[0-7%6]` | Two recipes per arm across slots 0–3 and 4–7, in table order | All eight tasks completed |
| `5264421` | Validate screen receipts and submit eligible slots 8–11 as a GPU array throttled at 6 | Completed, advanced slot 11 |
| `5267882_11` | Third `split2-t50` replicate | Completed in 42 min 12 s. Published weight, metadata and ingredient hashes verified. |

CPU preflight verified the W2 checksum, official evaluator configuration, model FLOP estimate, source fingerprints, frozen Magicoder files, distinct seed blocks and exact budgets. It reproduced the W41b mean from per-item receipts. Kuma accepted both job configurations after adding the L40S allocation required by the academic QoS for the short gate job.

On December 10, all eight screen tasks completed successfully in 42–45 minutes of allocated time. The collector originally required SciPy, which is absent in the frozen runtime. The updated collector computes the descriptive independent-seed interval using NumPy and verified all nine final soup receipts.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-0d48585-w52/runner/collect.sh'
```

## Two-replicate screen

| Arm | Overall | Δ vs W41b (pp) | Paired item 95% CI (pp) | Soup SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| W41b split2 (n=3) | 47.76% | — | — | 0.97 | 69.83% | 43.76% | 69.00% | 8.42% |
| parentsoup | 41.52% | −6.23 | [−8.72, −3.79] | 0.18 | 57.75% | 36.39% | 67.00% | 4.95% |
| split2x2 | 38.85% | −8.91 | [−11.24, −6.54] | 3.56 | 59.25% | 39.80% | 49.75% | 6.59% |
| hetero | 45.72% | −2.04 | [−4.36, +0.30] | 1.64 | 63.25% | 41.84% | 69.00% | 8.79% |
| split2-t50 | 50.19% | +2.43 | [+0.12, +4.78] | 0.53 | 82.75% | 43.20% | 68.75% | 6.04% |

**Python Math flags.** The second split2x2 soup scored 30.00%. The second parentsoup parent average scored 10.50% before its tail and 67.00% afterward. The first parentsoup parent average scored 73.50% before its tail and 67.00% afterward. The pre-tail parent averages scored 36.72% and 25.23% overall, respectively.

The gate submitted only `split2-t50-r03`. The three remaining arms finished screening below 47.0%. W41b's six split2 tail directories each contain only update 25, so the historical soup-t50 arm was skipped.

## Gated three-replicate W2 tail-50 panel

| Soup | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|
| split2-t50-r01 | 50.56% | 85.50% | 42.86% | 69.50% | 4.40% |
| split2-t50-r02 | 49.81% | 80.00% | 43.54% | 68.00% | 7.69% |
| split2-t50-r03 | 44.37% | 61.00% | 44.90% | 65.00% | 6.59% |
| Mean | 48.25% | 75.50% | 43.76% | 67.50% | 6.23% |
| Δ vs W41b (pp) | +0.49 | +5.67 | +0.00 | −1.50 | −2.20 |
| Paired item 95% CI (pp) | [−1.64, +2.68] | [+1.17, +10.17] | [−4.76, +4.76] | [−5.83, +3.00] | [−5.86, +1.10] |

All three W2 tail-50 soups cleared 55% on Python Math. Their overall descriptive seed interval versus W41b was [−3.24, +3.14] pp. The overall item interval spans zero. W52b adds three fresh W2 tail-50 replicates and extends the comparison to seed-123 and tail-75 soups. [W52b](w52b/RESULTS.md)
