# W38 SFT redesign

**Pending official results.** W38 tests whole-conversation attention, catalog mixture, update count, and two transfers of pretraining FLOPs into SFT. The submission reference is the stacked parent with 256-position rows and a 1,416-update LR horizon. At tail 25, W34 measured 42.31% versus 37.59% on fresh SFT seeds 3, 4 and 5, a gain of +4.72 pp with paired item 95% CI [+2.63, +6.79]. The earlier seeds 1, 2 and 42 gave +3.99 pp at tail 25 and +3.54 pp at tail 75. W38 tests stacked at tail 75 in strict mode on both frozen bases. [W34 confirmation](../reliability-gate/RESULTS.md) · [W28b recipe](../sft-parent-d14b/RESULTS.md)

## Parent context, mixture and updates

Use frozen seed-42 W2 and the frozen seed-123 20/40/40 repeat from the [d14 pretraining check](../pretrain-d14-check/RESULTS.md), with the same model, corpus and compute. Both bases have an old control in the original array and receive the stacked reference and a combined 512-position arm in supplemental arrays. All arms use SFT seeds 1, 2 and 42. The parent always starts from base weights with a fresh optimizer. The tail always starts from its seed-matched parent with a fresh optimizer.

| Parent arm | Context | Packing behavior | Catalog epochs | LR horizon | Parent updates | Tail limit |
|---|---:|---|---|---:|---:|---:|
| control | 192 | Existing best-fit packing and row clipping | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | 2,220 | 1,416 | 100 |
| stacked | 256 | Existing best-fit packing and row clipping | Same as control | 1,416 | 1,416 | 100 |
| stack512 | 512 | Whole rows, W36 boundary isolation | Same as control | 2,220 | 1,416 | 100 |
| stack512-short | 512 | Same as stack512 | Same as control | 1,416 | 1,416 | 100 |
| stack1024 | 1,024 | Whole rows, W36 boundary isolation | Same as control | 2,220 | 1,416 | 100 |
| rich512 | 512 | Same as stack512 | `gsm8k:16,mbpp:48,tinygsm:12,metamathqa:6` | 2,220 | 1,416 | 100 |
| rich512-more | 512 | Same as rich512 | Same as rich512 | 2,220 | 1,441 | 75 |

The historical 192-position parent can clip tool calls, terminal answers, or Python code. W36 logged up to 802 positions including the prompt and forced calculator output during official evaluation. The 512- and 1,024-position arms select training rows whose full official rendering fits in sequence length plus one shifted ID. The boundary adapter isolates each conversation's attention and embedding smear and resets its rotary positions. This tests the stack as a unit. It can increase usable long-answer supervision and make the available prefix at training resemble the single conversation the official solver sees. W36 measured a tail-only improvement of +1.16 pp with intervals crossing zero, and the W28/W28b 256-position parent results were +3.44 and −0.89 pp, respectively. The second base tests whether the bigger change transfers across starting weights. [W36 evidence](../train-infer-consistency/RESULTS.md)

Preflight renders only catalog training conversations and records membership and per-source length/target counts. The rich mixture increases TinyGSM and MetaMathQA shares, retains explicit MBPP repetition, and has enough rendered positions for the longest extended parent. W2's MBPP Easy accuracy at tail 75 was 5.13%. The whole-row arms can supervise the ends of longer Python solutions, and the per-subset readout can show whether they improve MBPP Easy as well as Python Math. The source-level counts in `preflight.json` record pool proportions, and each checkpoint records the assistant targets the trainer consumed. The supported catalog also lists Magicoder and SmolTalk. This screen keeps the frozen four-source build.

| Source | Catalog training rows | Complete at 512 | Complete at 1,024 |
|---|---:|---:|---:|
| GSM8K | 7,100 | 7,100 | 7,100 |
| MBPP | 446 | 444 | 446 |
| TinyGSM | 300,000 | 298,023 | 299,987 |
| MetaMathQA | 233,209 | 231,579 | 233,208 |

The CPU preflight passed for all arms. It checked the four built SFT manifests, both frozen base ledgers, tokenizer and source checksums, whole-row membership, and sufficient rendered positions for the prescribed updates. The rich512 pool contains 1,194,039,984 rendered IDs counting recipe repetitions.

All arms use 98,304 positions per optimizer update and 6,144 positions per microbatch. The four sequence shapes use 512 × 192, 384 × 256, 192 × 512 and 96 × 1,024 positions per update. The 1,024 arm is enabled if its compiled strict-precision median over logged probe steps 8–23 is at most twice the 512 median and at most 4.0 seconds per update. The probe runs 24 updates for each of the original three shapes on one L40S. SFT uses the [W27 strict adapter](../deterministic-training/RESULTS.md) in every arm, including strict deterministic algorithms and math SDPA with FA3 disabled. Parent LR uses initial fraction 0.8. The 1,416-update horizon completes the parent warmdown in both supplemental arms. The 192-position tail retains the published mixture `gsm8k:16,mbpp:8,tinygsm:0.125`, 150-step horizon, LR fraction 0.4 and component LRs. The +25 parent contrast holds the schedule fixed and uses the headroom available at the primary endpoint on a full-length base.

## Pretraining compute reallocation

[W24](../pretrain-data-budget/RESULTS.md) reuses W2 for its 4,737-update cold control and changes source coverage in its other arms, all at full length. Its intermediate checkpoints retain the 4,737-update learning-rate schedule. W38 reuses W24's exact-loader resume adapter and W2's catalog build. The shorter schedules require fresh bases because their cooldowns begin and end earlier. A fresh full-length control exercises the same adapter, GPU allocation and calendar window as the cuts. The three arms use the native four-rank W2 layout, full context 1,024, batch 512, microbatch 32 per rank, pretraining seed 42, and the 20/40/40 mixture. Warmdown remains 25% of each schedule. One allocation trains full, cut10, and cut20 on one set of devices.

Each fresh base receives the original final SFT recipe and the equal-update rich512 recipe. Removing 474 and 948 pretraining updates funds 2,528 and 5,056 extra parent SFT updates respectively, preserving the 100-update tail. The parent LR horizon scales from 2,220 to 6,183 and 10,147 updates. The original-recipe contrast measures the effect of the shortened base, the matched rich512 contrast measures added SFT updates at a fixed shortened base, and the full-to-short reallocated contrast measures the joint budget choice. The 10% and 20% cuts are two doses from one pretraining replicate. A winning joint recipe would still require a second independent matched pretraining block.

## Strict FLOP ledger

The analytic method charges 1,139,543,640 FLOPs per position from the pinned model's `estimate_flops()`. Pretraining charges 524,288 positions/update and SFT charges 98,304. Each line describes one lineage, and applies to all three SFT seeds. There are zero RL or model-based data-selection FLOPs.

| Base | Parent arm | Base updates | Parent updates | Pretraining FLOPs | SFT FLOPs at tail 75 | Total at tail 75 | Total at last trained tail |
|---|---|---:|---:|---:|---:|---:|---:|
| W2, seed-123 repeat, fresh full | control, stacked, stack512, stack512-short, stack1024 or rich512 as applicable | 4,737 | 1,416 | 2,830,116,177,932,451,840 | 167,024,351,697,960,960 | 2,997,140,529,630,412,800 | 2,999,941,072,080,076,800 |
| W2, seed-123 repeat | rich512-more | 4,737 | 1,441 | 2,830,116,177,932,451,840 | 169,824,894,147,624,960 | 2,999,941,072,080,076,800 | 2,999,941,072,080,076,800 |
| cut10 | control, rich512 | 4,263 | 1,416 | 2,546,925,325,422,428,160 | 167,024,351,697,960,960 | 2,713,949,677,120,389,120 | 2,716,750,219,570,053,120 |
| cut10 | reallocate | 4,263 | 3,944 | 2,546,925,325,422,428,160 | 450,215,204,207,984,640 | 2,997,140,529,630,412,800 | 2,999,941,072,080,076,800 |
| cut20 | control, rich512 | 3,789 | 1,416 | 2,263,734,472,912,404,480 | 167,024,351,697,960,960 | 2,430,758,824,610,365,440 | 2,433,559,367,060,029,440 |
| cut20 | reallocate | 3,789 | 6,472 | 2,263,734,472,912,404,480 | 733,406,056,718,008,320 | 2,997,140,529,630,412,800 | 2,999,941,072,080,076,800 |

## Kuma receipts

Scratch root is `/scratch/bche/cs433-sft-redesign-e4c296a-w38`.

| Stage | Job | Scope |
|---|---|---|
| Strict GPU probe | `5243625` | Completed. The 1,024 arm passed the throughput gate |
| Frozen-base recipe array | `5243628_[0-29%4]` | Queued. W2 in slots 0–14 and seed-123 in slots 15–29 |
| Four-rank pretrained bases | `5243630` | Queued. Full, cut10 and cut20 in one allocation |
| Strict compute transfer array | `5243632_[0-23%4]` | Pending after base job. Full in slots 0–5, cut10 in 6–14 and cut20 in 15–23 |
| W2 stacked reference and combined arm | `5244026_[0-5%2]` | Supplemental array. Stacked in slots 0–2 and stack512-short in slots 3–5 |
| Seed-123 stacked reference and combined arm | `5244028_[6-11%2]` | Supplemental array. Stacked in slots 6–8 and stack512-short in slots 9–11 |

The probe measured median strict parent update times of 1.155 seconds at 192 positions, 1.389 seconds at 512, and 1.790 seconds at 1,024. Once scheduled, budget roughly 7–9 hours for the three sequential bases. The frozen-base and compute-transfer arrays need several further hours each with four tasks active. Queue delays determine the calendar completion time. The first submission check rejected 48 GiB across eight CPU cores under the partition memory limit. The accepted launches use 40 GiB.

The supplemental arrays use `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38`. Their preflight verified the original staged files and frozen input hashes, checked both inherited base ledgers, and reproduced the original control's tail-75 FLOP total for both new arms. Both supplemental arrays were pending priority at 02:27 CET on 2026-12-09. Their launch uses a separate runner snapshot and leaves the original job definitions in place.

## Pending results

The primary endpoint is official validation at tail 75. Collect the unweighted mean of the four subset accuracies over SFT seeds 1, 2 and 42. The paired item bootstrap resamples 20,000 times within official subsets, preserving item and seed pairs. The paired seed t interval conditions on the trained bases. Report every frozen-base candidate against the old control and against stacked. Comparisons between the original and supplemental jobs pair the same seed, item and frozen base across arrays. The combined arm and stacked share the supplemental array on each base. A recipe win requires a positive tail-75 contrast and an item interval above zero on both bases against stacked. Retain the prespecified mixture, update-count and 512-horizon contrasts for interpretation. The fresh-base reallocation screen retains both comparisons against its contemporaneous full-length controls. Tail 50 and tail 100 where available, and validation-selected peaks over measured endpoints, are secondary.

| Primary recipe comparison | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Official |
|---|---:|---:|---:|---:|---:|
| Frozen-base controls and candidates | Pending | Pending | Pending | Pending | Pending |
| Fresh bases and reallocated lineages | Pending | Pending | Pending | Pending | Pending |

## Reproduction and collection

Stage the runner at `$SCRATCH_ROOT/runner` in a fresh Kuma root. Run `bash "$SCRATCH_ROOT/runner/prepare.sh"` and then `bash "$SCRATCH_ROOT/runner/submit.sh" all`. Preflight checks the protected evaluator and frozen trainer against archived hashes and records fresh SHA-256 hashes for the input checkpoints, tokenizer and built SFT artifacts. The collector checks official prediction IDs, configuration, per-subset totals and the saved ledger chain before reporting paired results.

```bash
ssh kuma 'bash /scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runner/collect.sh'
```

The collector reads both study snapshots and writes `jobs.psv` and `results.md` in the supplemental scratch root. Job states and the speed gate distinguish running or queued lineages from optional 1,024 arms skipped by the gate. To reproduce the supplement, stage the expanded runner in a fresh scratch root and call `bash runner/supplement.sh /scratch/bche/cs433-sft-redesign-e4c296a-w38` from that root.
