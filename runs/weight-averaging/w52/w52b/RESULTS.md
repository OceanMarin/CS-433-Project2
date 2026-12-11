# W52b split2 tail length and six-soup confirmation

**Complete.** W2 split2 at tail 50 averaged **46.19% across six soups** (SD **3.24 pp**), **−1.57 pp** versus W41b split2 (paired item 95% CI **[−3.37, +0.27]**). The three fresh W2 tail-50 soups averaged **44.13%**. The new three-soup arms averaged **44.76%** for W2 tail 75, **43.32%** for s123 tail 75, and **43.01%** for s123 tail 50. Every W52b soup cleared 55% on Python Math.

| Arm | Base | Parent updates / horizon | Tail updates | Replicates |
|---|---|---:|---:|---|
| s123-split2-t50 | s123 | 708 / 1,110 | 50 | 1–3 |
| w2-split2-t75 | W2 | 683 / 1,071 | 75 | 1–3 |
| s123-split2-t75 | s123 | 683 / 1,071 | 75 | 1–3 |
| w2-split2-t50 | W2 | 708 / 1,110 | 50 | W52 replicates 1–3 and W52b replicates 4–6 |

All soups use two independent strict deterministic lineages and equal weights. Both frozen d14 bases are at step 4,737 and cost 2,830,116,177,932,451,840 FLOPs. SFT adds exactly 1,516 updates at 112,021,697,986,560 FLOPs per update. Each candidate totals **2,999,941,072,080,076,800 FLOPs** with the shared base charged once. The seed-123 base is the frozen `d14-check/d14-20-40-40-s123` checkpoint with SHA-256 `42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d`.

Parents use the W52 whole-row stack512 recipe, with the LR horizon scaled from 2,220 updates by the ratio of parent updates to 1,416. The tails retain the 150-update horizon, fresh optimizer, 192-position batches of 512, and W52's fixed data mix and learning rates. Each W52b replicate uses a new seed block. Within each block, the first two seeds train the parents and the last two train their respective tails.

| Arm | First new seed block | Second new seed block | Third new seed block |
|---|---|---|---|
| s123-split2-t50 | 62101–62104 | 62201–62204 | 62301–62304 |
| w2-split2-t75 | 62111–62114 | 62211–62214 | 62311–62314 |
| s123-split2-t75 | 62121–62124 | 62221–62224 | 62321–62324 |
| w2-split2-t50 extension | 62431–62434 | 62531–62534 | 62631–62634 |

## Evaluation and collection

The collector reports official overall and subset means, overall soup SD, Python Math flags below 55%, and 95% intervals from 20,000 paired item bootstrap draws against both W41b split2 and the full six-soup W2 tail-50 panel. It compares the three fresh W2 confirmatory soups separately with the original three via the matched item IDs. The original W2 panel includes a third replicate selected by the two-score gate.

Scratch root `/scratch/bche/cs433-weight-averaging-0d48585-w52b`. Scored checkpoints are hard-linked with hashes into `/scratch/bche/results/checkpoints/sft/weight-averaging-w52b/<tag>/`. The extension follows the main array and requires the original W52 gate to have registered replicate 3.

| Kuma job | Work | Final verified state |
|---|---|---|
| `5267824_[0-8%6]` | Three s123 tail-50 soups and three tail-75 soups on each base | 9/9 completed, 41–44 minutes per task |
| `5267825_[9-11%6]` | W2 tail-50 replicates 4–6 | 3/3 completed, 42–43 minutes per task |

CPU preflight checked both base SHA-256 digests, distinct base ledgers, all twelve disjoint seed blocks and each exact total. Collection verified all twelve new official evaluation receipts. Archive weights and metadata were verified as hard links, and the weight, metadata and ingredient SHA-256 digests matched for all twelve soups.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-0d48585-w52b/runner/collect.sh'
```

## Final validation

| Arm | Soups | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall SD (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| W41b split2 | 3 | 47.76% | 69.83% | 43.76% | 69.00% | 8.42% | 0.97 |
| W52 W2 tail-50 original | 3 | 48.25% | 75.50% | 43.76% | 67.50% | 6.23% | 3.38 |
| s123-split2-t50 | 3 | 43.01% | 64.50% | 39.46% | 59.67% | 8.42% | 5.04 |
| w2-split2-t75 | 3 | 44.76% | 62.67% | 42.18% | 68.33% | 5.86% | 3.01 |
| s123-split2-t75 | 3 | 43.32% | 63.83% | 38.55% | 62.83% | 8.06% | 2.98 |
| W52b W2 tail-50 extension | 3 | 44.13% | 58.00% | 40.82% | 70.00% | 7.69% | 1.43 |
| w2-split2-t50 | 6 | 46.19% | 66.75% | 42.29% | 68.75% | 6.96% | 3.24 |

The three fresh W2 tail-50 soups averaged 44.13%, down 4.12 pp from the original three. Arithmetic fell from 75.50% to 58.00% across those panels, while Python Math rose from 67.50% to 70.00%. The six-soup tail-50 mean was 46.19%, with a paired item interval versus W41b spanning zero.

**Python Math check.** Zero W52b soups scored below 55%. The lowest score was 55.50% on s123-split2-t50-r03. All three original W2 tail-50 soups also passed.

## Paired contrasts

Each cell gives the candidate minus reference difference in percentage points and its paired item 95% interval. The seed intervals are descriptive given the small panels and the W52 gate. The six-soup W2 tail-50 panel serves as its own reference, and the W52b extension is compared separately against the disjoint original three.

| Arm | Reference | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall seed 95% CI |
|---|---|---|---|---|---|---|---|
| s123-split2-t50 | W41b split2 | −4.74 [−7.17, −2.30] | −5.33 [−10.17, −0.50] | −4.31 [−9.52, +0.68] | −9.33 [−14.67, −4.17] | +0.00 [−4.03, +4.03] | [−10.14, −0.47] |
| s123-split2-t50 | W2 split2-t50 (six) | −3.18 [−5.26, −1.08] | −2.25 [−6.58, +2.17] | −2.83 [−7.60, +1.81] | −9.08 [−13.25, −5.00] | +1.47 [−2.01, +5.31] | [−8.59, +1.61] |
| w2-split2-t75 | W41b split2 | −3.00 [−5.14, −0.88] | −7.17 [−11.50, −2.67] | −1.59 [−5.90, +2.95] | −0.67 [−5.17, +3.67] | −2.56 [−6.23, +1.10] | [−5.37, +0.42] |
| w2-split2-t75 | W2 split2-t50 (six) | −1.43 [−3.33, +0.44] | −4.08 [−8.33, +0.17] | −0.11 [−4.20, +3.97] | −0.42 [−4.17, +3.25] | −1.10 [−4.40, +2.20] | [−4.95, +2.33] |
| s123-split2-t75 | W41b split2 | −4.44 [−6.97, −1.92] | −6.00 [−11.17, −0.83] | −5.22 [−10.43, −0.00] | −6.17 [−11.67, −0.67] | −0.37 [−4.40, +3.66] | [−6.91, −1.13] |
| s123-split2-t75 | W2 split2-t50 (six) | −2.87 [−5.06, −0.70] | −2.92 [−7.50, +1.67] | −3.74 [−8.62, +1.13] | −5.92 [−9.75, −2.08] | +1.10 [−2.75, +5.31] | [−6.37, +0.81] |
| w2-split2-t50 | W41b split2 | −1.57 [−3.37, +0.27] | −3.08 [−6.83, +0.58] | −1.47 [−5.56, +2.61] | −0.25 [−4.08, +3.50] | −1.47 [−4.21, +1.28] | [−3.99, +1.04] |
| W52b W2 tail-50 extension | W52 W2 tail-50 original | −4.12 [−6.19, −2.09] | −17.50 [−22.33, −12.83] | −2.95 [−7.48, +1.59] | +2.50 [−1.00, +6.00] | +1.47 [−2.20, +5.13] | [−7.06, −0.41] |

## Per-soup scores

| Checkpoint | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Python Math check |
|---|---:|---:|---:|---:|---:|---|
| split2-t50-r01 | 50.56% | 85.50% | 42.86% | 69.50% | 4.40% | Pass |
| split2-t50-r02 | 49.81% | 80.00% | 43.54% | 68.00% | 7.69% | Pass |
| split2-t50-r03 | 44.37% | 61.00% | 44.90% | 65.00% | 6.59% | Pass |
| s123-split2-t50-r01 | 37.48% | 45.50% | 37.41% | 61.50% | 5.49% | Pass |
| s123-split2-t50-r02 | 44.22% | 63.50% | 41.50% | 62.00% | 9.89% | Pass |
| s123-split2-t50-r03 | 47.34% | 84.50% | 39.46% | 55.50% | 9.89% | Pass |
| w2-split2-t75-r01 | 42.88% | 56.50% | 43.54% | 66.00% | 5.49% | Pass |
| w2-split2-t75-r02 | 43.17% | 55.00% | 42.18% | 70.00% | 5.49% | Pass |
| w2-split2-t75-r03 | 48.23% | 76.50% | 40.82% | 69.00% | 6.59% | Pass |
| s123-split2-t75-r01 | 42.27% | 58.00% | 38.78% | 63.50% | 8.79% | Pass |
| s123-split2-t75-r02 | 46.68% | 77.50% | 37.41% | 63.00% | 8.79% | Pass |
| s123-split2-t75-r03 | 41.01% | 56.00% | 39.46% | 62.00% | 6.59% | Pass |
| w2-split2-t50-r04 | 43.08% | 52.00% | 44.22% | 69.50% | 6.59% | Pass |
| w2-split2-t50-r05 | 43.55% | 58.00% | 41.50% | 67.00% | 7.69% | Pass |
| w2-split2-t50-r06 | 45.76% | 64.00% | 36.73% | 73.50% | 8.79% | Pass |
