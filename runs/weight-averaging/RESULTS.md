# W41 uniform weight averaging on the W34 stacked recipe

**Pending official results.** Three within-lineage soups and three same-parent soups fit the strict 3e18 FLOP ceiling. A four-tail soup has **58,927,919,923,200 FLOPs** of headroom. The historical six-seed W34 reference is **41.80%**. The six-parent soup is **SCOUTING ONLY, not submittable**.

## Design

All variants use the W2 d14 base and the W34 stacked parent unchanged. The study fixes all ingredients and equal coefficients before soup evaluation. The first readout uses SFT parent seeds 1, 2, and 42. The six-seed readout adds 3, 4, and 5. Arithmetic accounts for much of the observed variation across lineages, so the question is whether averaging nearby weights dampens tail-order or checkpoint fluctuations while improving the official equally weighted score.

- **Within lineage.** Average parent 1,416 with tail 25, then separately test tail snapshots {25, 50} and {25, 50, 75, 100}. Each blend uses the same tail-25 ingredient as its paired control. For seeds 1, 2, and 42 this is W28b array `5238352`. For seeds 3, 4, and 5 this is the completed extension array `5244031`, stacked tasks 1, 3, and 5. These six default-mode archives already contain all required snapshots. Their tail-25 mean is **41.80%**, with **2.27 pp** sample seed SD. The earlier stopped-at-25 runs from the same three late-seed parents give a separate pooled reference of 42.07% with the first trio. No SFT training or data is required for the blends.
- **Same parent.** Each frozen W34 parent gets four strict W27 tail runs to update 25 on the fixed 150-update schedule. For parent seed `s`, the data-order seeds are `s`, `1000+s`, `2000+s`, and `3000+s`. The study derives a W5 wrapper that pins Torch's CPU and CUDA RNG to 42 while retaining W5's data-order permutation. The first strict tail is the contemporaneous control and is also the first ingredient of each nested uniform 2-, 3-, and 4-tail soup. The separately reported historical W34 scores describe the saved default-mode tails.
- **Cross parent (SCOUTING ONLY, not submittable).** Average the same six historical tail-25 weights used as controls for the within-lineage arm. W25b's official pre-RL start receipts identify the W28b tail-25 weights for the first trio. Compare the one output with the item-wise mean of its six ingredients. A single mixed weight file cannot estimate seed-to-seed variance after averaging.

## Exact unique training FLOPs

The W2 base ledger is **2,830,116,177,932,451,840** FLOPs. Each of the six independent stacked parents contributes **158,622,724,348,968,960** FLOPs. A 25-update tail contributes **2,800,542,449,664,000** FLOPs, derived from the frozen model's `estimate_flops()` and 98,304 positions per update. For checkpoints from one tail trajectory, the last ingredient's step covers all earlier steps. For different tails, each independent run contributes its full cost. Base and parent stages shared by ingredients count once.

| Arm | Inherited stages and tails | Exact FLOPs | Strict budget status |
|---|---|---:|---|
| Within lineage, parent + tail 25 | One base, one parent, tail through 25 | 2,991,539,444,731,084,800 | Within cap |
| Within lineage, two snapshots | One base, one parent, tail through 50 | 2,994,339,987,180,748,800 | Within cap |
| Within lineage, four snapshots | One base, one parent, tail through 100 | 2,999,941,072,080,076,800 | Within cap |
| Same parent, `k=1` | One base, one parent, two tails through 25 | 2,994,339,987,180,748,800 | Within cap |
| Same parent, `k=2` | One base, one parent, three tails through 25 | 2,997,140,529,630,412,800 | Within cap |
| Same parent, `k=3` | One base, one parent, four tails through 25 | 2,999,941,072,080,076,800 | Within cap |
| Same parent, `k=4`, budget calculation | One base, one parent, five tails through 25 | 3,002,741,614,529,740,800 | SCOUTING ONLY, not submittable |
| Cross parent | One base, six parents, six tails through 25 | 3,798,655,778,724,249,600 | SCOUTING ONLY, not submittable |

A fifth tail would require at least 25 fewer parent updates at the same FLOPs per update. The experiment stops at four tails per parent. The combined cost of running the comparison includes controls and branches outside each candidate's unique lineage. Weight averaging itself contributes zero training FLOPs. The official evaluator includes a budget tolerance in its own receipt. This study uses the exact integer ceiling for eligibility.

## Provenance and reproduction

Kuma scratch root is `/scratch/bche/cs433-weight-averaging-6a85a28-w41`. The official evaluator and frozen training stack are the same copies used by W34 and W27. `plan.json` records the six source lineages, paths, hashes, and matched controls. The staged `results/pretraining/sft-weights.csv` lacks these stacked checkpoint paths, so preflight hashes the weights and metadata directly in the frozen W28b and W34 run directories. Each recipe saves `nanochat/chatsft_checkpoints/<tag>/model_000000.pt` and its native `meta_000000.json`. The latter contains the output SHA-256, each ingredient's SHA-256 and exact rational weight, ancestor hashes, and the stage ledger.

The CPU preflight verified the frozen trainer, evaluator, tokenizer, data and base checksums, checked the six saved lineages and official control receipts, derived the exact model FLOPs, and loaded a hash-verified parent/tail soup through the native checkpoint loader. Slurm accepted the three test submissions and then issued the following live job IDs on December 9, 2026.

| Job | Work | L40S allocation | Time limit |
|---|---|---|---|
| `5251192` | Within-lineage soups on seeds 1, 2, 42, 3, 4, 5 | One GPU per task, array 0–5 with up to three concurrent tasks | 35 minutes per task |
| `5251194` | Strict single-tail controls and same-parent soups on the same six seeds | One GPU per task, array 0–5 with up to three concurrent tasks | 75 minutes per task |
| `5251195` | Cross-parent soup (SCOUTING ONLY, not submittable) | One GPU | 35 minutes |

At the 21:31 CET check, all 13 tasks were pending on priority with no projected Slurm start time. The collection command ran successfully and reported the pending evaluations. Expected execution after allocation is about 15–20 minutes per saved-lineage task, 25–35 minutes per strict task, and 5–10 minutes for the single diagnostic.

## Pending

The collector prints seed 1/2/42 and all-six means for every fixed recipe, overall and for all four subsets. It reports the paired per-item stratified bootstrap and paired seed t intervals, per-seed overall changes, and sample seed SD on each side. The cross-parent result is one diagnostic score and a paired item interval against the ingredient mean. The evaluator uses every one of the 638 validation items with the published official configuration.

```bash
ssh kuma 'bash /scratch/bche/cs433-weight-averaging-6a85a28-w41/runner/collect.sh'
```

The command also writes the rendered report to `results/REPORT.md` inside the scratch root.
