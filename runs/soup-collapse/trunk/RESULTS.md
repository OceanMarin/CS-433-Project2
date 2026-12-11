# W51d shared-trunk split2

**Shared trunks improved the s123 panel by 4.65–4.86 pp over independent split2-t50.** On W2, the point estimates were 1.19–2.04 pp lower than the independent control and both item intervals crossed zero. All 12 trunk soups scored **62.0–77.0%** on Python Math. The six matched controls also had no scores below 55%, so this experiment did not establish that a shared trunk reduces the collapse rate. The official evaluator and validation suite were identical across arms. [W52](../../weight-averaging/w52/RESULTS.md) · [W52b](../../weight-averaging/w52/w52b/RESULTS.md)

## Official tail-50 outcomes

| Base | Shared trunk | Overall mean | Soup SD (pp) | Python Math mean | Below 55% / below 40% | Δ vs independent (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---:|---|---:|---|
| W2 | 0, W52 control | 48.25% | 3.38 | 67.50% | 0/3 / 0/3 | — | — |
| W2 | 400 | 47.06% | 2.69 | 73.17% | 0/3 / 0/3 | −1.19 | [−3.34, +0.97] |
| W2 | 700 | 46.20% | 3.72 | 69.50% | 0/3 / 0/3 | −2.04 | [−4.24, +0.14] |
| s123 | 0, W52b control | 43.01% | 5.04 | 59.67% | 0/3 / 0/3 | — | — |
| s123 | 400 | 47.66% | 2.76 | 64.17% | 0/3 / 0/3 | +4.65 | [+2.61, +6.68] |
| s123 | 700 | 47.87% | 1.72 | 69.00% | 0/3 / 0/3 | +4.86 | [+2.78, +6.94] |

The independent controls use two 708-update parents with one 50-update tail per parent. W52's third W2 replicate was released by the original two-score gate. The intervals describe paired evaluation items conditional on the tested seed panels and frozen bases.

### Catalog compile check and weight distance

Eleven soups compiled all 24 catalog outputs. The remaining soup, s123 trunk 400 r03, failed two compiles and scored 64.00% on official Python Math. The six-failure rule and each official threshold agreed on **12 negative flags**. There were zero positive cases, so the catalog check's sensitivity to collapse remains unmeasured in W51d.

| Base | Trunk | Overall by replicate | Python Math by replicate | Compile failures / 24 | Tail relative L2 (%) | Tail cosine distance |
|---|---:|---|---|---|---|---|
| W2 | 400 | 49.84%, 44.46%, 46.88% | 77.00%, 70.50%, 72.00% | 0, 0, 0 | 35.52, 34.47, 35.80 | 0.06307, 0.05940, 0.06408 |
| W2 | 700 | 41.91%, 48.41%, 48.29% | 70.00%, 69.00%, 69.50% | 0, 0, 0 | 32.77, 32.01, 31.15 | 0.05369, 0.05110, 0.04849 |
| s123 | 400 | 46.49%, 50.81%, 45.68% | 64.00%, 64.50%, 64.00% | 0, 0, 2 | 38.81, 40.39, 40.22 | 0.07532, 0.08152, 0.08086 |
| s123 | 700 | 46.09%, 48.02%, 49.51% | 62.00%, 74.00%, 71.00% | 0, 0, 0 | 32.60, 33.22, 30.40 | 0.05313, 0.05514, 0.04618 |

Longer trunks produced closer final tail pairs. Trunk 400 ranged from 34.47% to 40.39% sampled relative L2. Trunk 700 ranged from 30.40% to 33.22%. W2's mean score was higher with trunk 400, while s123's two trunk means were close. Geometry therefore describes the effect of sharing more updates without identifying the best-scoring recipe.

## Design and receipts

| Base | Shared trunk updates | Continued updates per branch | Continuous parent horizon | Tail updates per branch | Total unique SFT updates | Exact ledger |
|---|---:|---:|---:|---:|---:|---:|
| W2 and s123 | 400 | 508 | 1,424 | 50 | 1,516 | 2,999,941,072,080,076,800 |
| W2 and s123 | 700 | 358 | 1,659 | 50 | 1,516 | 2,999,941,072,080,076,800 |

Each base and trunk length combination uses three disjoint five-seed blocks. The first seed supplies the trunk data order, the next two supply branch orders, and the final two supply tail orders. Both branches start from the same saved trunk weights and full optimizer state. The adapter continues the loader's absolute schedule progress and Muon momentum schedule at the fork while each branch starts a new shuffled data iterator. The 512-position whole-row parent and the W52 192-position fresh-optimizer tail use their original packing, model and hyperparameters. The branch checkpoint ledger records local work, and the soup's union counts the base and trunk once. The horizon is `round(2220 × (trunk + branch) / 1416)`.

The canary freezes 24 TinyGSM prompts from the catalog train split by SHA-256 order. The resulting `panel.json` records the catalog digest and selected IDs. Every matching catalog row is removed from all W51d parent and tail training. The official code validation suite is used only for an overlap check and the official benchmark. The inherited comparison checkpoints were trained before the holdout was frozen, so the prospective canary diagnosis is confined to the new W51d soups. Both score paths use the official solver. The canary checks compile success without executing candidate solutions or scoring their answers.

The collector reports every soup's four subset scores, sample SD, Python Math rates below 40% and 55%, relative L2 and cosine distance on the CPU audit's fixed tensor samples, and agreement between validation flags and the frozen rule of six or more compile failures out of 24 catalog prompts. The overall contrast uses the stratified paired item bootstrap versus the same-base independent split2-t50 control. The historical controls do not share the 24-row holdout.

Kuma scratch root is `/scratch/bche/cs433-soup-collapse-0d48585-w51d`; scored checkpoints publish in the original weight-averaging archive with SHA-256 receipts.

All 12 tasks in `5268818_[0-11%6]` completed with exit status `0:0` in 42–45 minutes each. CPU preflight compiled both optimizer-fork adapters against the frozen trainer, verified the two base hashes and model ledgers, and froze **24 prompts with 24 excluded rows**. The run verified optimizer restoration and schedule offsets in both branches of every soup, as well as the exact ledger after deduplicating the shared trunk. All 12 published checkpoints passed SHA-256 checks and hard-link identity checks against their scratch weights and metadata. [Collapse audit and interpolation diagnostics](../RESULTS.md)

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-collapse-0d48585-w51d/runner/collect.sh'
```
