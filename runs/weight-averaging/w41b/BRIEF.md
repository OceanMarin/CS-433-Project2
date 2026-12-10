# Brief: split2 soup, the best in-budget recipe (47.76%)

**Result.** Splitting the SFT budget into two independent lineages and averaging their weights scores **47.76%** on the 638-item validation suite. That is the mean of three soups with disjoint seeds, and the three soups differ by an SD of only 0.97 pp. The single-lineage control (W42 stack512, six seeds) scores 42.80%. The difference is **+4.96 pp**, with a paired item-bootstrap 95% CI of [+2.93, +6.99]. Every soup uses exactly 2,999,941,072,080,076,800 FLOPs, within the strict 3e18 cap without the tolerance. No RL is used, and all data are catalog rows.

## Recipe

1. **Base.** W2 d14 pretraining, unchanged: 4,737 updates on 20% FineWeb, 40% FineMath (full-budget selection) and 40% CodeParrot (full-budget selection), costing 2.830e18 FLOPs.
2. **Two independent SFT lineages** from that base, with different seeds (for example 101 and 102). Each lineage has two stages.
   - **Parent.** 733 updates on a 1,149-update LR horizon.
     - Settings: 512 positions, batch 192, mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, initial LR fraction 0.8.
     - Rows are whole conversations that fit in 512 positions (the W38/W42 stack512 row treatment).
   - **Tail.** 25 updates with a fresh optimizer.
     - Settings: 192 positions, batch 512, mixture `gsm8k:16,mbpp:8,tinygsm:0.125`, initial LR fraction 0.4, horizon 150.
     - Learning rates: embedding 0.3, unembedding 0.008, matrix 0.02.
3. **Soup.** Average the two final tail-25 weights uniformly, 0.5 each, to produce one model. The averaging costs no training FLOPs, and both lineages are charged in full.

Ledger: 2.830116e18 for the base, plus 2 × (733 + 25) SFT updates at 1.12022e14 each (1.69825e17), gives 2.999941e18.

## Results (tail 25, primary endpoint)

| Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ vs control (item 95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **split2** (3 soups) | **47.76%** | 69.83% | 43.76% | 69.00% | 8.42% | **+4.96 [+2.93, +6.99]** |
| split3 (3 × 480 updates) | 46.21% | 69.33% | 41.72% | 66.83% | 6.96% | +3.41 [+1.31, +5.58] |
| cut10 (10% shorter pretraining, 2 full parents) | 44.14% | 60.17% | 43.08% | 68.17% | 5.13% | +1.34 [−0.71, +3.38] |
| cut20 (20% shorter pretraining, 4 full parents) | 38.03% | 55.50% | 41.72% | 48.67% | 6.23% | −4.77 [−7.15, −2.38] |
| Control: W42 stack512, single lineage (6 seeds) | 42.80% | 62.42% | 39.80% | 66.42% | 2.56% | — |

The three split2 soups scored 48.88% (seeds 101/102), 47.28% (201/202) and 47.11% (301/302).

## What it means

- **Averaging independent lineages is the largest single gain we have found.** All four subsets improve. The largest gains are in Arithmetic (+7.4) and MBPP (+5.9).
- **It reduces seed variance.** Single lineages vary with an SD of about 2.6 to 3 pp across seeds. The soups vary with an SD of 0.97 pp. That makes split2 a far better submission than a lucky single seed, because a from-scratch rerun should land within about 1 pp.
- **Two lineages beat three, and pretraining should not be cut.** Each split3 parent is too short at 480 updates. Taking compute away from pretraining (cut10, cut20) loses.
- **Caveat: soups can fail on one subset.** In the scouting size curve, averaging finished W42 lineages over budget sometimes collapsed Python Math to 15–25%. The in-budget split2 soups did not show this. Check every subset before submitting a new soup.

## Next steps

- **W51** ports split2 to the stronger seed-123 base and to stack512-short and Magicoder parents.
- **W49b** packages split2-r01 as a submission and writes `runs/experiment-split2.sh`.

## Provenance

- Kuma root: `/scratch/bche/cs433-weight-averaging-6a85a28-w41b`.
- Soups: `/scratch/bche/results/checkpoints/sft/weight-averaging/<arm>-<replicate>/`, each with `ingredients.json` and `SHA256SUMS`.
- Jobs:
  - 5252655: size curve, SCOUTING ONLY, not submittable.
  - 5252657: strict branches.
  - 5252658: soup evaluations.
- Collector: `ssh kuma 'bash /scratch/bche/cs433-weight-averaging-6a85a28-w41b/runner/collect.sh'`.
- Full design and pre-registration: [RESULTS.md](RESULTS.md).
