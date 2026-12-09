# W39 pretraining mixtures at the SFT-only endpoint

**Pending.** W39 evaluates both warmdown candidates and the fresh seed-42 W2 control with two strict SFT recipes. The original recipe retains W39's prespecified tail-75 endpoint. The stacked recipe adds the submission-aligned tail-25 endpoint and also reports tail 75. Both use the official 638-item suite and the mean over SFT seeds 1, 2 and 42. A candidate needs a fresh, same-seed control pair at pretraining seed 123 before W39 calls its gain repeated.

## Design

W21's 0/60/40 warmdown scored **37.91%** against **35.36%** for its contemporaneous control at SFT tail 75, a **+2.55 pp** difference with paired item 95% interval **[+0.37, +4.83] pp** and SFT-seed 95% interval **[−8.89, +13.98] pp**. At that SFT-only endpoint, Arithmetic was **49.67%** versus **44.83%** in the fresh control and **55.17%** in historical W2. The other three changes against the fresh control were +0.23 pp GSM8K Easy, +3.67 pp Python Math and +1.47 pp MBPP Easy. W39 asks whether the anneal can retain its overall gain with better Arithmetic transfer. W34 runs the pure 0/60/40 confirmation in jobs 5241048–5241051. [W21](../pretrain-anneal-d14/RESULTS.md) · [W21 per-subset scores](../pretrain-anneal-d14/evidence/verified-report.md) · [W34](../reliability-gate/RESULTS.md)

| Arm | First 3,553 updates | Final 1,184 updates | Question |
|---|---|---|---|
| `control` | 20/40/40 | 20/40/40 | What does a fresh W2 recipe score in the same allocation and with strict SFT? |
| `retain` | 20/40/40 | 10/50/40 | Can keeping half of W2's FineWeb share retain a useful anneal gain and improve Arithmetic while holding the code quota fixed? |
| `targeted` | 10/45/45 | 10/50/40 | Does greater FineMath and CodeParrot exposure before warmdown improve the same annealed recipe? |

Weights are fetched-token proportions in FineWeb / FineMath / CodeParrot order. Both candidates use the same late mixture, which makes `targeted − retain` the contrast for the earlier mixture. Both also have prespecified contrasts against the same W2 control. Retaining some general web text could preserve natural number and short-question contexts absent from the pure late math/code mix. More stable-phase code exposure could help program generation, where W2 had 240 failed checks, runtime failures or syntax failures among 259 MBPP Easy failures. Neither mechanism has been measured in these arms. The 40% warmdown code quota preserves the W21 0/60/40 quota. The W11 quota-reset mechanism keeps corpus iterators and the packing buffer across the phase boundary. [W11](../pretrain-schedule/RESULTS.md) · [Failure analysis](../failure-analysis-d14/RESULTS.md)

W31 tests constant 40/40/20 and 10/45/45. W39 transitions out of 10/45/45 at warmdown and holds the corpus builds fixed. W24 changes shard capacity or FineMath quality at fixed target weights. W26's SFT format selections raised calculator use and negative-result subtraction accuracy while lowering Arithmetic overall. W39 prioritizes a mixture-only test with the frozen W2 sources, leaving a combination with the separately built W17 arithmetic-density pool for a later decision. [W31](../pretrain-mixture-d14/RESULTS.md) · [W24](../pretrain-data-budget/RESULTS.md) · [W26](../sft-arith-format/RESULTS.md) · [W17](../pretrain-arith/RESULTS.md)

W21's pure 0/60/40 recipe scored **34.24% versus 38.35%** in its seed-123 repeat, **−4.11 pp** at tail 75 with item 95% CI **[−6.28, −1.93] pp**. W39's existing recipes test partial FineWeb retention and earlier mixture weights as independent comparisons against the fresh W2 control. The W21 seed-42 scores provide historical context. [W34 seed-123 repeat](../reliability-gate/RESULTS.md)

## Pairing and compute

The three seed-42 bases run consecutively on the same four L40S GPUs. Each starts from scratch with W2's d14 full-attention architecture, four ranks, four microbatches of 32 sequences per rank, sequence length 1,024, 4,737 updates and the unchanged 0.25 LR warmdown. The pretraining runtime uses the W2 execution mode. The initialization audit checks per-rank parameter digests, first batch identity and progress after the first update. Seed 123 uses W34's initialization-only RNG fork. The control and retain loaders share the same stream through the boundary. The collector checks all four boundary receipts, including the packed-document-buffer hashes, and compares actual phase fetch shares against the declared schedules.

All arms use the frozen final SFT trainer, W27 strict deterministic configuration and official evaluator on the original validation inputs. The 1,416-update parent uses the 2,220 schedule, LR fraction 0.8 and `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The 100-update tail uses the 150 schedule, LR fraction 0.4 and `gsm8k:16,mbpp:8,tinygsm:0.125`. The report checks the strict CUDA receipts and GPU model and driver for each matched SFT seed, the stage lineage, and the official predictions. [Final SFT recipe](../sft-final-d14/RESULTS.md) · [W27 calibration](../deterministic-training/RESULTS.md)

The stacked readout uses the same parent mixture and LR fraction with **256 positions per row, 24 rows per microbatch, 384 rows per optimizer update**, and a **1,416-update LR horizon**. This completes the parent warmdown and preserves both 6,144 positions per microbatch and 98,304 per update. It uses the original W39 tail recipe and scores updates 25, 50, 75 and 100. W34 measured a **42.31% vs 37.59%** tail-25 mean on fresh SFT seeds 3, 4 and 5, a **+4.72 pp** gain with item 95% CI **[+2.63, +6.79] pp** on its frozen base. [W28b stacked configuration](../sft-parent-d14b/RESULTS.md) · [W34 confirmation](../reliability-gate/RESULTS.md)

Each lineage uses **2,830,116,177,932,451,840** base FLOPs and **2,999,941,072,080,076,800** total training FLOPs at tail 100 under the budget preflight. The reused W2 data has zero data-selection FLOPs. W39 uses zero RL FLOPs.

A candidate qualifies for seed 123 if its tail-75 gain over the seed-42 control is at least +2.00 pp and its paired item interval is above zero. The repeat must gain at least +1.00 pp and at least half the screen effect against its fresh seed-123 control. If both arms qualify, they share that new control. The report gives each base pair its own paired item and SFT-seed intervals, then equally weights the two base-pair deltas and calculates a paired pretraining-seed t interval with one degree of freedom. A two-pair repeat remains a limited estimate of base-seed variability. W22 measured 6.88–9.33 pp rebuild gaps in comparisons against historical W2. Historical W2 is a descriptive benchmark in the report. [W22](../variance-audit/RESULTS.md)

## Kuma receipts

Scratch root is `/scratch/bche/cs433-pretrain-sft-only-w39-e4c296a`.

| Seed-42 arm | Shared four-GPU pretraining and BPB job | Original strict SFT array | Stacked strict SFT array |
|---|---:|---:|---:|
| Control | `5243604` | `5243605` | `5244038` |
| Retain | `5243604` | `5243606` | `5244039` |
| Targeted | `5243604` | `5243607` | `5244040` |

The base allocation started at **02:17 CET on December 9** on `kl016`. The control log passed update 321. At the subsequent queue check all six SFT arrays were pending on `afterok:5243604`, and each maps tasks 0, 1 and 2 to SFT seeds 1, 2 and 42. The bases run consecutively inside one allocation, so Slurm releases the arrays when the shared allocation completes. Each SFT task requests 90 minutes. The new stacked jobs and original-recipe jobs have separate checkpoint tags and result paths.

Kuma preflight checked the frozen source fingerprints, tokenizer and validation SHA-256 values, final-recipe trainer and evaluator copies, and the per-lineage FLOP cap. The adapted loader matched the native inputs, targets and cursors across the first update on all four ranks. A simulated early boundary also exercised the quota reset with an existing document buffer. Slurm accepted all four resource requests. The collector rendered the historical W2 reference and marked the new arms pending.

The stacked preflight checked the confirmed parent dimensions and horizon, the unchanged input checksums, and **2,991,539,444,731,084,800 projected FLOPs at tail 25**. Slurm accepted all three new requests, and the combined collector rendered both readouts with the new results pending.

## Pending results

| Base recipe | Tail 75 overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|
| Historical W2 | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% |
| W39 control, seed 42 | Pending | Pending | Pending | Pending | Pending |
| W39 retain, seed 42 | Pending | Pending | Pending | Pending | Pending |
| W39 targeted, seed 42 | Pending | Pending | Pending | Pending | Pending |

Tail updates 50 and 100 are sensitivity endpoints. The collector reports validation-selected peaks separately from the fixed-tail scores.

| Stacked base recipe | Tail 25 | Tail 75 | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|---:|
| W39 control, seed 42 | Pending | Pending | Pending | Pending | Pending | Pending |
| W39 retain, seed 42 | Pending | Pending | Pending | Pending | Pending | Pending |
| W39 targeted, seed 42 | Pending | Pending | Pending | Pending | Pending | Pending |

## Reproduction and collection

Deploy the original runner as `runner/` and the stacked extension as its sibling `stacked/` in a fresh Kuma scratch root. Run `bash runner/prepare.sh`, `bash runner/submit.sh check 42`, `bash runner/submit.sh submit 42`, `bash stacked/submit.sh check 42` and `bash stacked/submit.sh submit 42`. Collect both profiles from any machine with the Kuma alias.

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-sft-only-w39-e4c296a/stacked/collect.sh'
```

It prints and writes `readouts.md` with both profiles, retains the original `results.md`, and records Slurm states in `job-receipts.psv` and `stacked/job-receipts.psv`. For an approved seed-123 repeat, the original submission command automatically includes the fresh control, and the stacked extension can attach to that same allocation by passing seed 123.
