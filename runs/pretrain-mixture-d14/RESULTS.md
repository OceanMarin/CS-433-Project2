# W31 constant pretraining mixtures at d14

**Neither constant mixture separated from the fresh 20/40/40 control at the prespecified tail-75 endpoint.** Control averaged **35.37%**, `40/40/20` (`web40`) averaged **35.71%** (**+0.34 pp**, paired item 95% CI [−2.00, +2.69], paired SFT-seed 95% CI [−11.19, +11.86]), and `10/45/45` (`targeted45`) averaged **36.22%** (**+0.84 pp**, paired item 95% CI [−1.50, +3.18], paired SFT-seed 95% CI [−12.68, +14.37]). The fresh control trailed historical W2 (39.55%) by −4.18 pp (item [−6.43, −1.90]). Max lineage FLOPs is 2.999941072080e18 (within 3e18).

## Candidate selection

| Arm | FineWeb / FineMath / CodeParrot fetched weights | Hypothesis |
|---|---|---|
| `control` | 20/40/40 | Measures the W2 recipe in the same submission and runtime. |
| `web40` | 40/40/20 | Tests whether broader web exposure helps transfer while retaining a Python source. At d12, this recipe beat 20/40/40 by +3.78 pp at Combo B tail 75, with item and SFT-seed intervals above zero. Its tail-100 difference was −0.42 pp. |
| `targeted45` | 10/45/45 | Tests the other side of W2 by moving 10 points of general web budget equally into math and Python. FineMath helped at d12. Two validation subsets use Python outputs, and the d14 no-CodeParrot recipe lost 7.59 pp at tail 75 against historical W2. This loss came mainly from Arithmetic, so the code-task gain remains a hypothesis. |

The d14 comparison from W7 scored W2 at 39.55% and 60/40/0 at 31.97%. In that order, common FineWeb BPB was 1.029535 and 0.985434, FineMath BPB was 0.681865 and 0.710034, and CodeParrot BPB was 0.443802 and 1.069113. At d12, increasing CodeParrot from 0% to 20% to 40% lowered its BPB from 1.075826 to 0.544012 to 0.463071 while the corresponding tail-75 means fell from 32.98% to 32.34% to 28.56%. Domain BPB measures language modeling transfer on that held-out stream. The final-recipe validation endpoint decides the mixture ranking. [d12 mixture sweep](../pretrain-mixture-full/RESULTS.md) · [d14 check](../pretrain-d14-check/RESULTS.md)

W24 measured 1.51 FineMath and 1.36 CodeParrot effective fetch epochs in W2. Documents fetched on their second traversal supplied 20.63% of loss positions across those two sources. W2's nominal 40% CodeParrot fetch weight delivered 18.50% of packed targets. At the same total fetch volume, 40/40/20 implies about 1.51 FineMath and 0.68 CodeParrot fetch epochs, and 10/45/45 implies about 1.70 and 1.53. These are planning ratios. Crop-and-pack changes total fetch volume and packed shares, so the report includes observed final rank-zero cursor epochs. Keeping all corpus builds fixed isolates changes in mixture weights. The 10% FineWeb floor keeps some web exposure and limits the increase in repetition. W24 studies added shard capacity at fixed mixture and W21 changes weights during warmdown. W30 had no available proxy receipt at design freeze. [W24 epoch audit](../pretrain-data-budget/RESULTS.md)

## Matched protocol

Each base starts at trainer seed 42, uses d14 full attention, four L40S ranks, 4,737 updates, global batch 512 × 1,024, device batch 32 and warmdown ratio 0.25. Each arm uses one set of weights for the entire schedule. The runner follows the d14 check's base and SFT workflow and verifies each saved base's model config, trainer arguments, optimizers, manifest fingerprints and ledger against the W2 settings. The control's checkpoint loader cursors must also match W2. Common BPB uses the exact held-out W2 source builds and 10,485,760 positions per source across four ranks, with ordered token digests and byte counts compared to historical W2.

The unchanged final SFT parent trains for 1,416 updates on the 2,220-step schedule at initial LR fraction 0.8 with `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The tail trains for 100 updates on the 150-step schedule at initial LR fraction 0.4 with `gsm8k:16,mbpp:8,tinygsm:0.125`. The official evaluator captures item results at updates 50, 75 and 100. Total lineage FLOPs are 2.997140529630413e18 at tail 75 and 2.999941072080077e18 at tail 100. RL and neural data-selection FLOPs are zero. [Final SFT recipe](../sft-final-d14/RESULTS.md)

The item intervals pair official item IDs across models and SFT seeds, stratified by subset. The seed intervals pair the three SFT runs and condition on the trained bases. W22 observed same-recipe base rebuild gaps of 6.88–9.33 pp, so the contemporaneous contrasts are screens for replication. Validation-selected peaks are reported separately from fixed-tail means. [W22 variance audit](../variance-audit/RESULTS.md)

## Jobs and provenance

The scratch root is `/scratch/bche/cs433-pretrain-mixture-d14-w31-86676bb`.

| Kuma job | Tasks | Verified state at 17:48 CET, December 8 |
|---|---|---|
| `5238677` (`0–2`) | Pretraining and common BPB. Tasks 0, 1 and 2 are control, web40 and targeted45, respectively. Four L40S per task, one task at a time, five-hour limit each. | COMPLETED (`0:0`, ~1h 56–58m each) |
| `5238679` (`0–8`) | Final recipe SFT and official evaluation. Tasks 0–2 use control, 3–5 use web40 and 6–8 use targeted45. Seed order is 1, 2, 42 within each block. One L40S per task, up to three concurrent, 90-minute limit each. | COMPLETED (`0:0`, 31–32 min each) |

The CPU preflight computed exactly `2,830,116,177,932,451,840` base training FLOPs and `2,999,941,072,080,076,800` total at tail 100. Bash syntax, Python compilation, frozen inputs and SFT/evaluator hashes passed. The collector rendered the historical W2 reference and pending new arms. The first queue snapshot estimated a 20:51 CET start on December 8, and the submission dry run had estimated 06:26 CET on December 9. Allow about 8–11 hours from first start if jobs run consecutively. Any additional GPU queue delay can shift completion. [Preflight receipt](evidence/preflight.json) · [Queue receipt](evidence/queue.txt)

## Results

### Held-out BPB and final loader epochs

| FineWeb/FineMath/CodeParrot | FineWeb BPB | FineMath BPB | CodeParrot BPB | Final rank-0 epochs |
|---|---:|---:|---:|---|
| 20/40/40 control | 1.030377 | 0.682049 | 0.443773 | 1 / 2 / 2 |
| 40/40/20 | 0.998975 | 0.696435 | 0.532196 | 1 / 2 / 1 |
| 10/45/45 | 1.067243 | 0.667860 | 0.426804 | 1 / 2 / 2 |
| 20/40/40 historical W2 | 1.029535 | 0.681865 | 0.443802 | — |

### Official validation (three-seed means, seeds 1, 2, 42)

| Base | Tail 50 | Tail 75 (primary) | Tail 100 |
|---|---:|---:|---:|
| Historical W2 | 38.04% | 39.55% | 38.31% |
| 20/40/40 control | 35.59% | **35.37%** | 33.94% |
| 40/40/20 (`web40`) | 37.62% | **35.71%** | 37.69% |
| 10/45/45 (`targeted45`) | 37.26% | **36.22%** | 35.82% |

### Paired changes in percentage points

| Contrast | Tail step | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `40/40/20 − control` | 50 | +2.03 | [-0.46, +4.53] | [-8.66, +12.72] | +4.83 | +4.08 | +0.67 | -1.47 |
| `40/40/20 − control` | **75** | **+0.34** | [-2.00, +2.69] | [-11.19, +11.86] | -0.83 | +0.68 | +1.50 | +0.00 |
| `40/40/20 − control` | 100 | +3.75 | [+1.57, +5.98] | [-11.22, +18.73] | +11.33 | +2.95 | +1.83 | -1.10 |
| `10/45/45 − control` | 50 | +1.67 | [-0.85, +4.14] | [-3.86, +7.21] | -1.17 | +8.16 | +1.17 | -1.47 |
| `10/45/45 − control` | **75** | **+0.84** | [-1.50, +3.18] | [-12.68, +14.37] | -3.83 | +3.17 | +3.67 | +0.37 |
| `10/45/45 − control` | 100 | +1.88 | [-0.55, +4.31] | [-16.88, +20.65] | +4.83 | +2.27 | +1.17 | -0.73 |
| `control − historical W2` | **75** | **-4.18** | [-6.43, -1.90] | [-15.05, +6.68] | -7.83 | -3.63 | -4.17 | -1.10 |

### Validation-selected peaks

- 20/40/40 control: peak three-seed mean 35.59% at tail 50; peak individual checkpoint 40.46% at tail 75, seed 42.
- 40/40/20: peak three-seed mean 37.69% at tail 100; peak individual checkpoint 43.40% at tail 50, seed 42.
- 10/45/45: peak three-seed mean 37.26% at tail 50; peak individual checkpoint 40.38% at tail 100, seed 1.
- 20/40/40 historical W2: peak three-seed mean 39.55% at tail 75; peak individual checkpoint 41.28% at tail 50, seed 2.

## Reproduction

On Kuma, deploy this study directory as `runner/` in a fresh scratch root. Run `bash runner/prepare.sh`, `bash runner/submit.sh train` and `bash runner/submit.sh sft` in that order. The preparation step checks the frozen W2 manifests, tokenizer, evaluator inputs, shared trainer hashes and FLOP budget. Slurm checks the resource requests before submission. The collector renders available BPB and verified complete three-seed arms while listing pending seeds.

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-mixture-d14-w31-86676bb/runner/collect.sh'
```

The collector writes Slurm state receipts and `results.md` at the scratch root.
