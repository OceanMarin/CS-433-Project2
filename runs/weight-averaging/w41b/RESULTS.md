# W41b cross-parent stack512 soups under the strict compute cap

**W41 measured 47.08% for a six-parent soup at 3,798,655,778,724,249,600 FLOPs (SCOUTING ONLY, not submittable).** Its six original W34 tail-25 weights averaged 41.80%. The soup gained +5.28 pp overall, with a paired item 95% interval of [+2.68, +7.91] pp, and scored 72% on Arithmetic against about 57% for its ingredients. W41b tests whether independent parents can retain the benefit under 3e18 FLOPs. The W42 stack512 single-lineage control scored 42.80%. [W41](../RESULTS.md) · [W42](../../stack512-confirm/RESULTS.md)

## Pre-registration

**Tail 25 is the primary endpoint throughout.** The recipe uses uniform weights fixed before evaluation. Stage 1 examines the effect of soup size with the six W34 stacked and six W42 stack512 tail-25 checkpoints, using seeds 1, 2, 42, 3, 4, and 5. For each recipe it evaluates all 15 pairs, 10 triples sampled from 20, six quadruples sampled from 15, and all six quintuples. Python's `random.Random(43341)` draws without replacement in increasing size order from combinations in the stated seed order. Both recipes use identical groups. W42 also contributes one six-parent soup. The W34 six-parent score above was already evaluated by W41. This yields 75 new official evaluations. Group SD describes dispersion among overlapping ingredient subsets. The single soup at size six has no sample SD.

| Size | W34 new soups | W42 new soups | Unique training FLOPs | Status |
|---:|---:|---:|---:|---|
| 1 | Reuse 6 | Reuse 6 | 2,991,539,444,731,084,800 | Within cap |
| 2 | 15 | 15 | 3,152,962,711,529,717,760 | SCOUTING ONLY, not submittable |
| 3 | 10 | 10 | 3,314,385,978,328,350,720 | SCOUTING ONLY, not submittable |
| 4 | 6 | 6 | 3,475,809,245,126,983,680 | SCOUTING ONLY, not submittable |
| 5 | 6 | 6 | 3,637,232,511,925,616,640 | SCOUTING ONLY, not submittable |
| 6 | Reuse prior diagnostic | 1 | 3,798,655,778,724,249,600 | SCOUTING ONLY, not submittable |

Stage 2 fixes four designs before Stage 1 scores arrive. Split2 and split3 keep the full W2 base and divide its 1,516 available SFT updates among independent stack512 parents and tails. The parent horizon scales in proportion to its update count, rounded to the nearest integer. Each branch receives its own 25-update tail before averaging, preserving diversity through the final 192-position specialization and matching the original W41 intervention. The cut arms reuse the exact W38 bases with shortened pretraining schedules and allocate the maximum whole number of full W42 parents plus tails. No new pretraining is required. All parents and tails use the strict W27 adapter and the W42 catalog builds, row treatment, and learning-rate settings. [W38](../../sft-redesign/RESULTS.md) · [W27](../../deterministic-training/RESULTS.md)

Each arm has three soup replicates with disjoint seeds within the arm. Replicate 1 takes the first `k` seeds from 101–104, replicate 2 from 201–204, and replicate 3 from 301–304. Each branch starts with a fresh optimizer at its parent's beginning and at tail start. The reference is the six independent W42 stack512 single-lineage checkpoints at tail 25. Each arm's pre-registered contrast computes the mean correctness of its three soups minus the mean correctness of the six controls for each validation item. The 95% interval uses 20,000 paired item resamples stratified by official subset, with equal subset weight. Report the overall and four subset means, sample SD across the three soup replicates, and paired item intervals. These intervals condition on the tested lineages and frozen base checkpoints.

## Strict budget ledger per replicate

The gate uses exact integer FLOPs and counts each shared base once and every parent and tail in full. Each update costs **112,021,697,986,560** FLOPs at 98,304 positions. One tail contributes **2,800,542,449,664,000** FLOPs.

| Arm | Base FLOPs | Parents × updates | Parent horizon | Tail updates per branch | Total FLOPs |
|---|---:|---:|---:|---:|---:|
| split2 | 2,830,116,177,932,451,840 | 2 × 733 | 1,149 | 25 | 2,999,941,072,080,076,800 |
| split3 | 2,830,116,177,932,451,840 | 3 × 480 | 753 | 25 | 2,999,829,050,382,090,240 |
| cut10 | 2,546,925,325,422,428,160 | 2 × 1,416 | 2,220 | 25 | 2,869,771,859,019,694,080 |
| cut20 | 2,263,734,472,912,404,480 | 4 × 1,416 | 2,220 | 25 | 2,909,427,540,106,936,320 |
| Single W42 control | 2,830,116,177,932,451,840 | 1 × 1,416 | 2,220 | 25 | 2,991,539,444,731,084,800 |

## Provenance and collection

Kuma scratch root is `/scratch/bche/cs433-weight-averaging-6a85a28-w41b`. The frozen recipe manifests are `curve.json` and `budget.json`. Each scored soup publishes the weight and native metadata by hard link in `/scratch/bche/results/checkpoints/sft/weight-averaging/<arm>-<replicate>/`, along with `ingredients.json` and `SHA256SUMS`. The ingredients record includes the exact uniform coefficients, all ingredient paths and digests, full training ledgers and the soup digest.

CPU preflight checked both six-seed official archives, the frozen evaluator and strict trainer source manifests, the SHA-256 and exact ledger of each base, and a shared device for the publication hard links. Slurm accepted the curve before budget preflight and training submission.

| Kuma job | Tasks | Concurrency cap | Per-task time limit | State at 00:11 CET on December 10 |
|---|---:|---:|---:|---|
| `5252655`, diagnostic curve (SCOUTING ONLY, not submittable) | 75 | 6 | 25 minutes | Pending on GPU QoS. Provisional first allocation 01:02 CET |
| `5252657`, strict parent and tail branches | 33 | 6 | 80 minutes | Pending on priority |
| `5252658`, budget soup evaluation | 12 | 6 | 25 minutes | Pending on successful completion of `5252657` |

## Pending

The collector recovered the historical size-one means of 41.80% for W34 and 42.80% for W42, with seed SDs of 2.27 and 2.64 pp. The 75 new diagnostic scores and the 12 budget-eligible soup scores were pending. The collection command prints array states, the per-size means and SDs as each size finishes, each scored soup's subset results, and the stage-2 contrasts once the three replicates per arm finish. It also writes `results/REPORT.md` in the scratch root.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-6a85a28-w41b/runner/collect.sh'
```
