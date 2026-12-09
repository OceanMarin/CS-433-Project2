# Warmdown data annealing at full-budget d14

**The 0/60/40 warmdown led the fresh control by 2.55 percentage points at the primary tail-75 checkpoint.** It averaged **37.91%** across seeds 1, 2 and 42 versus **35.36%** for the fresh 20/40/40 control. The paired item 95% interval was **[+0.37, +4.83] pp** and the paired SFT-seed interval was **[−8.89, +13.98] pp**. Its mean advantage was about 2.5 pp at all three tails. The other two anneals finished within 0.3 pp of the control at tail 75 and below it at tails 50 and 100.

The fresh control trailed historical W2 (**39.55%**) by **4.19 pp** at tail 75 under the same native four-rank layout. The 0/60/40 arm reached **40.37%** at its validation-selected tail 100. At the primary tail 75, its 37.91% mean remained below the historical W2 mean. Across the tested SFT seeds the gains varied substantially, and there was one base per arm.

## Design

All arms start at seed 42 and use W2's original built corpus and tokenizer, d14 full-attention architecture, 512 sequences of length 1,024 per update, and 4,737 updates. They use the 40-update warmup and 0.25 warmdown ratio. The first 3,553 updates use 20/40/40 FineWeb/FineMath/CodeParrot. For the final 1,184 updates, the W11 loader keeps its iterators and packing buffers, and resets fetched-token quotas in the three annealing arms. The control keeps its existing quotas throughout.

| Arm | Warmdown FineWeb / FineMath / CodeParrot | Hypothesis |
|---|---|---|
| `control` | 20 / 40 / 40 | Measure a fresh constant-mixture run under the same execution setup. |
| `math60` | 0 / 60 / 40 | Replicate the W11 mixture switch. W11's d12 comparison gained 2.50 pp at tail 75 with fixed Combo B, including 11.00 pp on Arithmetic. |
| `math80` | 0 / 80 / 20 | Test whether concentrating the warmdown further on FineMath improves math outcomes enough to offset reduced code exposure. |
| `code60` | 0 / 40 / 60 | Keep the original FineMath share and spend the removed FineWeb share on Python code. W2's MBPP Easy mean was 5.13%, with failed checks, runtime errors and syntax errors accounting for 240 of 259 failures. |

The latest W2 checkpoint before the boundary is update 3,000. It includes a model and all four optimizer shards. Its rank-zero loader metadata stores row-group cursors and fetched-token totals. Native resume advances beyond the saved row group and starts with an empty packer, so it would change the training stream before the anneal. Each arm therefore starts from initialization and uses W2's native four-rank layout on four L40S GPUs, with four microbatches of 32 sequences per rank per update. This restores the reduction layout used in W2. The preflight compares packed token IDs and cursors against the native W2 loader for one full update, and the base verifier compares archived rank-zero cursors at 1,000, 2,000 and 3,000 for every arm and through 4,737 for the control. Across arms, the report checks all four warmdown boundary records, including hashes of the ordered packing buffers. Prior cold rebuilds and SFT repeats motivate the fresh matched control.

The budget preflight derives 2,830,116,177,932,451,840 pretraining FLOPs and holds the parent cap at 1,416 updates on the 2,220-step schedule with initial LR fraction 0.8 and `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. Each tail runs 100 updates on the 150-step schedule with initial LR fraction 0.4 and `gsm8k:16,mbpp:8,tinygsm:0.125`. At tail 100 the lineage totals 2,999,941,072,080,076,800 FLOPs. RL and data-selection FLOPs are zero. The final SFT trainer and official evaluator come from the frozen final-d14 study. [W11](../pretrain-schedule/RESULTS.md) · [Failure analysis](../failure-analysis-d14/RESULTS.md) · [Cold rebuild](../d14-cold-rebuild/RESULTS.md) · [Final SFT](../sft-final-d14/RESULTS.md)

## Kuma receipts

| Arm | Pretraining and BPB job | Dependent SFT array |
|---|---:|---:|
| `control` | `5236705` | `5236604` |
| `math60` | `5236706` | `5236606` |
| `math80` | `5236707` | `5236608` |
| `code60` | `5236708` | `5236610` |

The preflight matched W2 corpus fingerprints, tokenizer and validation checksums, d14 FLOPs, and the first update's packed inputs, targets and cursors for all four ranks. Each base job requests four L40S GPUs for 4 h 30 min, including held-out BPB. Historical four-GPU d14 rebuilds took approximately 1 h 56 min to 3 h 13 min. The academic QoS limits `bche` to four GPUs across studies, so each base needs a full four-GPU slot. The SFT tasks request one GPU for up to 90 min, at most two tasks active per arm and subject to the same user cap. Array tasks 0, 1 and 2 map to seeds 1, 2 and 42.

The original single-GPU base jobs `5236603`, `5236605`, `5236607` and `5236609` were cancelled before execution. Each existing SFT array was repointed to its replacement base using `afterok` before the original jobs were cancelled.

All four base jobs and all twelve SFT array tasks completed with exit code `0:0`. Bases took 1 h 55 min to 1 h 57 min including BPB. The SFT tasks took 30 min 44 s to 34 min 03 s. [Slurm receipts](evidence/job-receipts.psv)

The scratch root is `/scratch/bche/cs433-pretrain-anneal-d14-24da165`. Its `preflight.json`, `source.sha256`, `submitted.psv` and `logs/` record the frozen inputs and job provenance. The earlier submission receipts are under `single-gpu-submission/`.

## Three-seed validation means

| Arm | Tail 50 | Tail 75 (primary) | Tail 100 |
|---|---:|---:|---:|
| Fresh 20/40/40 | 35.69% | 35.36% | 37.87% |
| 0/60/40 | 38.18% | 37.91% | 40.37% |
| 0/80/20 | 34.03% | 35.07% | 36.78% |
| 0/40/60 | 33.67% | 35.13% | 34.68% |
| Historical W2 | 38.04% | 39.55% | 38.31% |

| Anneal minus fresh control | Tail 50 Δ (pp) | Tail 75 Δ (pp) | Tail 75 item 95% CI (pp) | Tail 75 SFT-seed 95% CI (pp) | Tail 100 Δ (pp) |
|---|---:|---:|---|---|---:|
| 0/60/40 | +2.49 | +2.55 | [+0.37, +4.83] | [−8.89, +13.98] | +2.50 |
| 0/80/20 | −1.67 | −0.28 | [−2.42, +1.87] | [−14.45, +13.88] | −1.09 |
| 0/40/60 | −2.02 | −0.23 | [−2.42, +1.94] | [−16.31, +15.85] | −3.19 |

At tail 75, 0/60/40 changed Arithmetic by +4.83 pp, GSM8K Easy by +0.23 pp, Python Math by +3.67 pp and MBPP Easy by +1.47 pp. The matched seed deltas were +5.69, +4.69 and −2.74 pp. The paired item bootstrap uses the same sampled validation item IDs within each subset across both arms and all seeds. The paired t interval conditions on the particular pretrained bases and measures variability over the three SFT seeds. The [full report](evidence/verified-report.md) includes paired sensitivity intervals, all seed and subset scores, fetched-token shares and validation-selected peaks.

## Common held-out BPB

| Base | FineWeb | FineMath | CodeParrot |
|---|---:|---:|---:|
| Historical W2 | 1.029535 | 0.681865 | 0.443802 |
| Fresh 20/40/40 | 1.029837 | 0.681739 | 0.443714 |
| 0/60/40 | 1.138587 | 0.663122 | 0.436082 |
| 0/80/20 | 1.135963 | 0.657345 | 0.475981 |
| 0/40/60 | 1.141156 | 0.672821 | 0.404287 |

The ordered token digests and byte counts matched across all five bases within each source, over 10,485,760 positions per source. The four warmdown boundary records matched across W21 arms, including the packing buffer hashes. The 0/80/20 arm had the lowest FineMath BPB and the 0/40/60 arm had the lowest CodeParrot BPB. Their validation means remained below the fresh control at each scored tail.

## Fresh control versus historical W2

The tail-75 gap of −4.19 pp had a paired item 95% interval of [−6.30, −2.01] pp and an SFT-seed interval of [−16.71, +8.32] pp. The subset gaps were largest in Arithmetic (−10.33 pp) and Python Math (−4.67 pp). At tails 50 and 100 the mean gaps were −2.34 and −0.45 pp. The largest held-out BPB difference was 0.000302, and the two base checkpoint files have distinct SHA-256 digests. This is one observation of end-to-end variation from rebuilding W2 and rerunning SFT under the same four-rank pretraining layout. It gives W17, W18 and other comparisons to archived W2 a scale for interpreting rebuild variation. Their selection effects still require controls trained in their own batches. [Historical weight digest](evidence/w2-original-weight.sha256)

## Compute and catalog

The final audit checks all 20 saved base ledgers, 12 SFT parent ledgers and 48 saved SFT tail ledgers, including the unevaluated tail-25 checkpoints. It verifies the lineage totals, official evaluator configuration and item-level evidence for all 36 new evaluations. The maximum is **2,999,941,072,080,076,800 FLOPs** at tail 100, below the strict `3e18` cap.

The [staged catalog](catalog/) contains all four original base metadata files, the 36 official summaries with predictions and tail metadata, [base weight digests](catalog/base-weights.sha256), and [SFT weight paths](catalog/sft-weights.csv). The base weight copies under `/scratch/bche/results/checkpoints/pretraining/anneal-d14/` were checked against the original W21 files. The repository's unmodified index builder verified all four bases and 36 W21 evaluations in a temporary catalog with the two required team references.

## Reproduction and collection

Deploy the runner files to a fresh scratch root under `runner/`. From the Kuma login node, run `bash runner/prepare.sh`, `bash runner/submit.sh check` and `bash runner/submit.sh submit`. For the submitted study, collect Slurm states and render verified results from any machine with the Kuma alias:

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-anneal-d14-24da165/runner/collect.sh'
```

The command writes `job-receipts.psv` and `results.md` in the scratch root. The final audit, including the paired historical comparison, was run separately from the frozen training runner:

```bash
ssh kuma 'p=/scratch/bche/cs433-pretrain-anneal-d14-24da165; source "$p/runner/setup.sh"; "$python" "$p/finalization/report.py" "$p"'
```
