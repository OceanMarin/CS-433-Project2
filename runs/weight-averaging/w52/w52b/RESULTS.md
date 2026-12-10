# W52b split2 tail length and six-soup confirmation

**W52b pending.** W52's gated W2 tail-50 panel averaged 48.25% (SD 3.38 pp, paired item 95% CI versus W41b −1.64 to +2.68 pp) after its third replicate scored 44.37%. W51's seed-123 split2 tail-25 panel averaged 50.04%. W52b crosses longer tails with both bases and adds three fresh W2 tail-50 soups to the W52 panel. [W52](../RESULTS.md) · [W51](../../w51/RESULTS.md)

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

| Kuma job | Work | Initial verified state |
|---|---|---|
| `5267824_[0-8%6]` | Three s123 tail-50 soups and three tail-75 soups on each base | Pending on `QOSGrpGRES` |
| `5267825_[9-11%6]` | W2 tail-50 replicates 4–6 | Pending after successful completion of `5267824` and W52 gate `5264421` |

CPU preflight checked both base SHA-256 digests, distinct base ledgers, all twelve disjoint seed blocks and each exact total. GPU training and W52b evaluations are pending.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-0d48585-w52b/runner/collect.sh'
```
