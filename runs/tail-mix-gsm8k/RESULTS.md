# GSM8K-oriented tail mixes on W2 split2-t50

**Complete.** No arm cleared the extension gate. Raising GSM8K repetition to 24 left the two-block GSM8K Easy mean at **44.90%** (delta **0.00 pp**, paired item 95% CI **[−4.08, +4.08]**). Doubling the TinyGSM fraction changed GSM8K Easy by **−2.72 pp**, and adding 5% MetaMathQA changed it by **−2.38 pp**. The MetaMathQA arm also lost **35.25 pp** on Arithmetic (CI **[−40.25, −30.25]**). All six treatment soups cleared 55% on Python Math.

The promoted W59 package scores 52.49% overall, with 45.58% on GSM8K Easy. The 42.86% GSM8K Easy result belongs to the earlier W52 r01 execution. The prespecified gate required an improvement of strictly more than 1.00 overall percentage point on both paired screen blocks. [Promoted package](../submission-split2-t50/README.md)

## Catalog and arms

The SFT registry lists GSM8K train (calculator-formatted), TinyGSM (Python solutions), GSM8K-derived MetaMathQA (text solutions), MBPP, Python Magicoder, and SmolTalk. MetaMathQA is the additional dedicated math-word-problem source. Pretraining-only FineMath stays outside SFT. Arm C uses the first 5% of the frozen standard-pipeline MetaMathQA training build, roughly 11.7k rows against 113.6k GSM8K row presentations in the default mix. The weight makes a limited text-solution diversification at fixed tail updates. It measures a recipe shift, including the change in relative exposures to other sources.

| Arm | Tail mixture |
|---|---|
| Control | `gsm8k:16,mbpp:8,tinygsm:0.125` |
| A | `gsm8k:24,mbpp:8,tinygsm:0.125` |
| B | `gsm8k:16,mbpp:8,tinygsm:0.25` |
| C | `gsm8k:16,mbpp:8,tinygsm:0.125,metamathqa:0.05` |

All treatments and freshly run controls use the same frozen current W59 deterministic tail trainer and official evaluator. Every tail loads its parent weights with a fresh optimizer and runs to update 50 on the 150-step schedule. The context, batching, and learning rates match W59. The two tails are averaged uniformly in float64 and cast back to checkpoint dtype. Each soup charges the shared W2 base once, both 708-update parents, and the two 50-update tails, totaling **2,999,941,072,080,076,800 FLOPs**. The additional training per fresh soup is the two tails, **11,202,169,798,656,000 FLOPs**.

## Paired blocks

Fresh tail seeds use frozen, mutually disjoint archived W2 parent pairs. Each block reuses its two parent weights for every arm and its default-mix control. The promoted block's parent seeds are 52131/52132 and its tail seeds are 52133/52134. Its control is the byte-verified 52.49% W59 package with matched per-item receipts. The other parent pairs were produced by the historical strict deterministic W52/W52b trainer. Pairwise contrasts hold parent bytes, tail seed, and strict tail execution fixed within a block.

| Block | Frozen parents | Tail seeds | Status |
|---|---|---|---|
| r00 | Promoted W59 r01 | 52133 / 52134 | Complete |
| r01 | W52b W2 r04 | 65133 / 65134 | Complete |
| r02 | W52b W2 r05 | 65233 / 65234 | Gate closed |
| r03 | W52b W2 r06 | 65333 / 65334 | Gate closed |
| r04 | W52 W2 r02 | 65433 / 65434 | Gate closed |

The collector reports official overall and subset scores, a Python Math flag below 55%, and 20,000 paired item bootstrap draws stratified by subset. For each arm, it includes the two individual screen contrasts, their mean, and any three-block confirmation separately. The dependent gate compares exact item-derived mean scores, and only eligible arms and fresh default controls run in the extension.

## Kuma and reproduction

CPU preflight verified all ten parent weights, distinct stage UIDs, the shared W2 base digest, all frozen source fingerprints, the W59 policy SHA-256 and the reproduction of its item score. Screen tasks **`5273415_0`** and **`5273415_1`** completed in 15 min 5 s and 18 min 27 s, respectively. Dependent gate **`5273416`** completed and launched no extensions. All seven new checkpoints passed archive SHA-256 verification.

Scratch root `/scratch/bche/cs433-tail-mix-gsm8k-6351f3e`. Scored weights and metadata are hard-linked with SHA-256 under `/scratch/bche/results/checkpoints/sft/tail-mix-gsm8k/`.

```bash
ssh kuma 'bash /scratch/bche/cs433-tail-mix-gsm8k-6351f3e/runner/run.sh collect'
```

## Mean official scores

| Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Python Math below 55% |
|---|---:|---:|---:|---:|---:|---:|
| Paired default controls | 46.47% | 63.75% | 44.90% | 71.75% | 5.49% | 0/2 |
| A, GSM8K 24 repeats | 45.94% | 62.75% | 44.90% | 69.50% | 6.59% | 0/2 |
| B, TinyGSM 25% | 44.53% | 62.75% | 42.18% | 68.25% | 4.95% | 0/2 |
| C, MetaMathQA 5% | 36.55% | 28.50% | 42.52% | 70.25% | 4.95% | 0/2 |

## Paired item contrasts

Each cell shows a change in percentage points and its paired item 95% CI. The intervals condition on these two blocks. The two default controls differ by 49.50 pp on Arithmetic, which makes the within-block pairing important.

| Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---|---|---|---|---|
| A | −0.54 [−2.47, +1.35] | −1.00 [−5.00, +3.00] | 0.00 [−4.08, +4.08] | −2.25 [−6.25, +1.75] | +1.10 [−1.65, +4.40] |
| B | −1.94 [−4.07, +0.19] | −1.00 [−5.00, +3.00] | −2.72 [−8.16, +2.72] | −3.50 [−7.75, +0.75] | −0.55 [−3.85, +2.75] |
| C | −9.92 [−12.20, −7.69] | −35.25 [−40.25, −30.25] | −2.38 [−7.82, +3.06] | −1.50 [−5.75, +2.75] | −0.55 [−3.30, +2.20] |

| Contrast | Block | Overall | Arithmetic | GSM8K Easy |
|---|---|---|---|---|
| A | W59 | −0.06 [−2.52, +2.45] | −2.00 [−5.00, +1.00] | +0.68 [−6.12, +7.48] |
| A | Fresh | −1.02 [−3.99, +1.97] | 0.00 [−7.50, +7.50] | −0.68 [−6.12, +4.76] |
| B | W59 | −3.61 [−6.38, −0.84] | −8.50 [−13.00, −4.00] | −1.36 [−8.84, +6.12] |
| B | Fresh | −0.27 [−3.45, +2.88] | +6.50 [−0.50, +13.50] | −4.08 [−11.56, +3.40] |
| C | W59 | −11.90 [−14.98, −8.84] | −45.50 [−53.00, −38.00] | 0.00 [−7.48, +7.48] |
| C | Fresh | −7.94 [−11.11, −4.80] | −25.00 [−32.00, −18.00] | −4.76 [−11.56, +2.04] |

## Per-soup scores

| Checkpoint | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|
| W59 submission | 52.49% | 88.50% | 45.58% | 71.50% | 4.40% |
| A r00 | 52.44% | 86.50% | 46.26% | 71.50% | 5.49% |
| B r00 | 48.88% | 80.00% | 44.22% | 68.00% | 3.30% |
| C r00 | 40.59% | 43.00% | 45.58% | 70.50% | 3.30% |
| Fresh default | 40.45% | 39.00% | 44.22% | 72.00% | 6.59% |
| A r01 | 39.43% | 39.00% | 43.54% | 67.50% | 7.69% |
| B r01 | 40.18% | 45.50% | 40.14% | 68.50% | 6.59% |
| C r01 | 32.51% | 14.00% | 39.46% | 70.00% | 6.59% |
