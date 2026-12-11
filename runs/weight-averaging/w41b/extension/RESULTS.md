# W41b W2 split2 tail-25 confirmation

**Complete.** W41b’s W2 split2 tail-25 recipe averaged **47.53% across six soups** (SD **2.39 pp**), **+1.34 pp** over the six-soup W2 tail-50 panel (paired item 95% CI **[−0.19, +2.86] pp**). The three fresh soups averaged **47.30%** and all six cleared the 55% Python Math threshold. The observed mean favors tail 25, with an overall interval that spans zero. [W41b](../RESULTS.md) · [Tail-50 confirmation](../../w52/w52b/RESULTS.md)

## Recipe and compute

Each soup uses the frozen W2 d14 base at update 4,737 and two independent strict deterministic lineages. Each lineage trains its whole-row stack512 parent for 733 updates on a 1,149-update LR horizon, then trains its 192-position tail for 25 updates using a fresh optimizer and the 150-update horizon. The seed is reused within each parent–tail lineage, as in W41b. The two tail checkpoints are averaged uniformly by accumulating their floating point parameters in float64 and casting back to the checkpoint dtype.

| Soup | Parent and tail seed, lineage 1 | Parent and tail seed, lineage 2 |
|---|---:|---:|
| split2-r04 | 64101 | 64102 |
| split2-r05 | 64201 | 64202 |
| split2-r06 | 64301 | 64302 |

Each ledger counts the W2 base once at 2,830,116,177,932,451,840 FLOPs and charges 1,516 SFT updates at 112,021,697,986,560 FLOPs per update. The total is **2,999,941,072,080,076,800 FLOPs** per soup. The runner verifies deterministic-training receipts and exact stage ledgers before publication.

## Queue and collection

Kuma job `5272122_[0-2%3]` completed all three tasks on L40S under the academic QoS. Scratch root `/scratch/bche/cs433-weight-averaging-0d48585-w41b-extension`. Verified weight and metadata hard links and all three SHA-256 manifests under `/scratch/bche/results/checkpoints/sft/weight-averaging-w41b-extension/`.

The three Slurm tasks completed in 44 min 9 s, 42 min 38 s, and 42 min 58 s. A detached windowless watcher detected all three publication receipts.

CPU preflight verified the W2 hash, disjoint seeds, recipe schedule and ledgers, and reproduced both archived means from the official item receipts. The primary contrast compares the mean of the full six-soup tail-25 panel with the frozen six-soup tail-50 panel. The collector uses 20,000 paired item bootstrap draws stratified by the four equally weighted subsets, reports fresh and combined means with sample SD, and flags each soup scoring below 55% on Python Math.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-0d48585-w41b-extension/runner/run.sh collect'
```

## Official validation

| Panel | Soups | Overall | Overall SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original tail-25 | 3 | 47.76% | 0.97 | 69.83% | 43.76% | 69.00% | 8.42% |
| Fresh tail-25 | 3 | 47.30% | 3.63 | 66.67% | 47.17% | 67.67% | 7.69% |
| Combined tail-25 | 6 | 47.53% | 2.39 | 68.25% | 45.46% | 68.33% | 8.06% |
| Six-soup tail-50 | 6 | 46.19% | 3.24 | 66.75% | 42.29% | 68.75% | 6.96% |

| Tail-25 soup | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Python Math check |
|---|---:|---:|---:|---:|---:|---|
| split2-r01 | 48.88% | 71.50% | 44.22% | 71.00% | 8.79% | Pass |
| split2-r02 | 47.28% | 66.50% | 44.22% | 68.50% | 9.89% | Pass |
| split2-r03 | 47.11% | 71.50% | 42.86% | 67.50% | 6.59% | Pass |
| split2-r04 | 50.23% | 75.00% | 43.54% | 72.50% | 9.89% | Pass |
| split2-r05 | 48.42% | 73.50% | 51.70% | 63.00% | 5.49% | Pass |
| split2-r06 | 43.24% | 51.50% | 46.26% | 67.50% | 7.69% | Pass |

## Paired contrasts versus six-soup tail-50

The paired item intervals condition on the observed soup panels and quantify uncertainty over validation items. The tail-50 panel includes the original gated W52 group and the three fresh W52b soups.

| Metric | Combined tail-25 Δ (pp) | Combined paired item 95% CI (pp) | Fresh tail-25 Δ (pp) | Fresh paired item 95% CI (pp) |
|---|---:|---|---:|---|
| Overall | +1.34 | [−0.19, +2.86] | +1.11 | [−0.86, +3.05] |
| Arithmetic | +1.50 | [−1.58, +4.58] | −0.08 | [−4.00, +3.83] |
| GSM8K Easy | +3.17 | [−0.23, +6.58] | +4.88 | [+0.79, +8.96] |
| Python Math | −0.42 | [−3.42, +2.67] | −1.08 | [−4.67, +2.42] |
| MBPP Easy | +1.10 | [−1.65, +4.03] | +0.73 | [−3.30, +4.76] |
