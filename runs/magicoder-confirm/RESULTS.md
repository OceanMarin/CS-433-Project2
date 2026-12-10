# W44 Magicoder confirmation

**Pending.** W44 tests whether the W37 low-dose gain persists on three new paired W2 seeds and on the seed-123 pretraining repeat. The primary endpoint is the six-pair W2 mean at tail 75. The secondary endpoint is tail 25, as used in W34. A win requires all three tail-75 conditions:

1. The W2 six-seed paired item 95% interval for the overall change lies above zero.
2. The s123 three-seed overall contrast is positive.
3. MBPP Easy rises on both bases.

## Design

The control reproduces W38 stack512-short. Both arms use a complete-conversation 512-position parent, batch 192, microbatch 12, 1,416 updates on a 1,416-update horizon, initial LR fraction 0.8, and `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The treatment adds `magicoder:5`, five catalog passes using W37's unchanged complete-row selection. The unchanged 192-position tail uses batch 512, microbatch 32, `gsm8k:16,mbpp:8,tinygsm:0.125`, 150-update horizon, stop 100, initial LR fraction 0.4 and a fresh optimizer. Strict deterministic training uses the released W38 adapter and matched one-rank NVIDIA L40S software and driver settings. [W37 recipes](../mbpp-lift/magicoder512/RESULTS.md) · [W38 recipes](../sft-redesign/RESULTS.md) · [W27 deterministic calibration](../deterministic-training/RESULTS.md)

W2 reuses W38 control tasks `5244026_3`–`5244026_5` and W37 low-dose tasks `5244068_0`–`5244068_2`, all in seed order 1, 2, 42. W2 trains both arms for seeds 3, 4, 5. On s123, W44 reuses W38 control tasks `5244028_9`–`5244028_11` and trains the low-dose arm for seeds 1, 2, 42. All nine reused lineages retained the tail-25 weights. W44 evaluates those weights directly and reads the original official scores and per-item outputs for tails 50, 75 and 100. Each fresh lineage is evaluated at all four checkpoints.

W37's low dose adds breadth to the parent code supervision with 8,567 distinct complete Magicoder rows. On the historical W2 seed set, MBPP Easy rose from 4.76% to 8.06% at tail 75. Arithmetic rose from 44.33% to 63.67%, and the three-subset change excluding Arithmetic was −0.05 pp, with paired item 95% CI [−2.46, +2.39]. The new seed pairs test the MBPP lift and overall contrast prospectively, and s123 tests whether both gains transfer to another frozen base.

The official validation score weights the four subsets equally. The paired item interval stratifies 20,000 bootstrap resamples within each subset, sharing sampled IDs across arms and seeds. The paired seed interval uses seed-level contrasts and a Student t critical value. The report includes the old and prospective W2 three-seed panels, the six-seed W2 panel, and the s123 panel. The Arithmetic-excluded contrast weights GSM8K Easy, Python Math and MBPP Easy equally. The report identifies the highest mean over the four checkpoints for each arm and seed panel under validation selection.

## Strict FLOP ledger

Both bases and both arms use the same training position count at every endpoint. Pretraining uses the frozen 4,737-update bases. Each SFT update has 98,304 positions at 1,139,543,640 FLOPs per position. The launcher verifies the checkpoint ledgers before scoring and publication.

| Through stage | Cumulative FLOPs per lineage |
|---|---:|
| Pretraining | 2,830,116,177,932,451,840 |
| Parent 1,416 | 2,988,738,902,281,420,800 |
| Tail 25 | 2,991,539,444,731,084,800 |
| Tail 50 | 2,994,339,987,180,748,800 |
| Tail 75 | 2,997,140,529,630,412,800 |
| Tail 100 | 2,999,941,072,080,076,800 |

## Kuma provenance and collection

Scratch root `/scratch/bche/cs433-magicoder-confirm-6a85a28-w44`. The jobs publish the scored weights and metadata as hard links under `/scratch/bche/results/checkpoints/sft/magicoder-confirm/<arm>-<base>-s<seed>-t<step>/`. Each directory gets a `SHA256SUMS` receipt covering both files. `preflight.json` records the historical jobs, data fingerprints, ledger settings and runtime. Preflight verified the frozen source and input manifests, nine reused training lineages, their saved checkpoints, and 27 archived official evaluations. The collector reproduced the historical tail-75 means while the new arrays were queued.

| Kuma array | Work | Task order | Time limit |
|---|---|---|---|
| `5251233_[0-8%3]` | Nine fresh training lineages with four evaluations each | Tasks 0–5 alternate control and low for W2 seeds 3, 4, 5. Tasks 6–8 train s123 low for seeds 1, 2, 42. | 2 h/task |
| `5251235_[0-8%3]` | Nine tail-25 evaluations of archived weights | Tasks 0–5 alternate control and low for W2 seeds 1, 2, 42. Tasks 6–8 score s123 control for seeds 1, 2, 42. | 25 min/task |

Kuma accepted both arrays on December 9 at 21:36 CET. At 22:46 CET all nine reuse tasks and fresh tasks 0–2 had completed with exit code `0:0`. The collector verified the hard-link identities and SHA-256 receipts for 48 scored checkpoints across those 12 lineages. Fresh task 3 had started deterministic parent updates on `kl007`. Tasks 4–8 were queued. About two 43–45 minute waves of fresh work remained if the scheduler kept three slots available.

```bash
ssh kuma 'bash /scratch/bche/cs433-magicoder-confirm-6a85a28-w44/runner/collect.sh'
```

The collection command prints the report and saves it as `results.md` in the scratch root.

## Pending results

The tail-75 decision, tail-25 contrast, Arithmetic-excluded intervals, validation-selected peaks and checkpoint digests await the W44 jobs.
