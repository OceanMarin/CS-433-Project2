# W38 SFT redesign

**Stack512 scored 41.56% on W2 and 40.63% on the seed-123 base at tail 75, ahead of stacked by +1.37 and +1.70 pp.** Both paired item intervals crossed zero, so stack512 did not clear the prespecified win criterion. Rich512 and stack512-short had stronger effects on seed 123. Cut10 and cut20 reallocation scored 39.34% and 37.05%, versus 34.17% for the contemporaneous full-length control.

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
| Frozen-base recipe array | `5243628_[0-29%4]` | Completed. W2 in slots 0–14 and seed-123 in slots 15–29 |
| Four-rank pretrained bases | `5243630` | Completed. Full, cut10 and cut20 in one allocation |
| Strict compute transfer array | `5243632_[0-23%4]` | Completed. Full in slots 0–5, cut10 in 6–14 and cut20 in 15–23 |
| W2 stacked reference and combined arm | `5244026_[0-5%2]` | Completed. Stacked in slots 0–2 and stack512-short in slots 3–5 |
| Seed-123 stacked reference and combined arm | `5244028_[6-11%2]` | Completed. Stacked in slots 6–8 and stack512-short in slots 9–11 |

The probe measured median strict parent update times of 1.155 seconds at 192 positions, 1.389 seconds at 512, and 1.790 seconds at 1,024. The first submission check rejected 48 GiB across eight CPU cores under the partition memory limit. The accepted launches use 40 GiB.

The supplemental arrays use `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38`. Their preflight verified the original staged files and frozen input hashes, checked both inherited base ledgers, and reproduced the original control's tail-75 FLOP total for both new arms. Their launch uses a separate runner snapshot and leaves the original job definitions in place.

## Official validation at tail 75

Means use SFT seeds 1, 2 and 42. The main table pairs each arm with its same-base 192-position control. The contrasts below give the stacked-reference and compute-reallocation readouts. The collector verified **192** scored lineages and found no missing or skipped arms. The largest exact ledger was **2,999,941,072,080,076,800 FLOPs**.

| Base | Recipe | Tail | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ vs same-base control (pp) | Paired item 95% CI | Paired seed 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| w2 | control | 75 | 36.72% | 47.00% | 33.33% | 62.17% | 4.40% | — | — | — |
| w2 | stack512 | 75 | 41.56% | 54.67% | 40.59% | 67.33% | 3.66% | +4.84 | [+2.72, +6.96] | [-3.91, +13.59] |
| w2 | stack1024 | 75 | 38.07% | 45.17% | 34.69% | 65.83% | 6.59% | +1.35 | [-0.77, +3.49] | [-17.21, +19.91] |
| w2 | rich512 | 75 | 40.79% | 51.83% | 39.23% | 67.33% | 4.76% | +4.07 | [+1.82, +6.28] | [-8.18, +16.31] |
| w2 | rich512-more | 75 | 40.75% | 55.00% | 38.32% | 66.00% | 3.66% | +4.02 | [+1.93, +6.19] | [-4.38, +12.42] |
| s123 | control | 75 | 35.04% | 44.83% | 32.43% | 60.33% | 2.56% | — | — | — |
| s123 | stack512 | 75 | 40.63% | 57.00% | 34.24% | 66.50% | 4.76% | +5.59 | [+3.25, +8.00] | [+1.50, +9.68] |
| s123 | stack1024 | 75 | 39.65% | 53.00% | 39.68% | 63.00% | 2.93% | +4.61 | [+2.56, +6.71] | [-11.60, +20.83] |
| s123 | rich512 | 75 | 42.97% | 65.83% | 39.46% | 63.67% | 2.93% | +7.93 | [+5.80, +10.08] | [-6.26, +22.13] |
| s123 | rich512-more | 75 | 42.23% | 61.67% | 38.78% | 63.33% | 5.13% | +7.19 | [+4.91, +9.46] | [-3.99, +18.36] |
| w2 | stacked | 75 | 40.20% | 55.67% | 36.05% | 64.67% | 4.40% | +3.47 | [+1.45, +5.53] | [-15.75, +22.69] |
| w2 | stack512-short | 75 | 38.66% | 44.33% | 40.36% | 65.17% | 4.76% | +1.93 | [-0.39, +4.27] | [-2.13, +6.00] |
| s123 | stacked | 75 | 38.93% | 48.67% | 37.41% | 64.50% | 5.13% | +3.89 | [+1.64, +6.19] | [-9.53, +17.30] |
| s123 | stack512-short | 75 | 44.96% | 69.67% | 39.23% | 66.17% | 4.76% | +9.92 | [+7.67, +12.19] | [-1.27, +21.11] |
| full | control | 75 | 34.17% | 33.83% | 35.60% | 62.50% | 4.76% | — | — | — |
| full | rich512 | 75 | 32.62% | 26.83% | 35.83% | 62.33% | 5.49% | -1.55 | [-3.75, +0.66] | [-10.79, +7.69] |
| cut10 | control | 75 | 32.92% | 32.17% | 33.79% | 61.33% | 4.40% | — | — | — |
| cut10 | rich512 | 75 | 36.70% | 42.33% | 36.05% | 64.00% | 4.40% | +3.78 | [+1.62, +5.97] | [+2.35, +5.20] |
| cut10 | reallocate | 75 | 39.34% | 47.33% | 39.91% | 66.83% | 3.30% | +6.42 | [+4.12, +8.76] | [-10.87, +23.72] |
| cut20 | control | 75 | 35.73% | 37.83% | 36.51% | 63.83% | 4.76% | — | — | — |
| cut20 | rich512 | 75 | 39.10% | 46.00% | 39.68% | 68.17% | 2.56% | +3.37 | [+0.99, +5.77] | [-2.20, +8.93] |
| cut20 | reallocate | 75 | 37.05% | 44.50% | 43.99% | 57.50% | 2.20% | +1.31 | [-1.00, +3.59] | [-5.34, +7.97] |

### Paired contrasts against stacked and planned recipe or budget contrasts

| Candidate | Control | Mean difference (pp) | Paired item 95% CI | Paired seed 95% CI |
|---|---|---:|---|---|
| w2/rich512 | w2/stack512 | -0.77 | [-2.93, +1.38] | [-17.55, +16.00] |
| w2/rich512-more | w2/rich512 | -0.04 | [-1.83, +1.72] | [-5.93, +5.84] |
| w2/control | w2/stacked | -3.47 | [-5.50, -1.43] | [-22.69, +15.75] |
| w2/stack512 | w2/stacked | +1.37 | [-0.64, +3.39] | [-9.30, +12.03] |
| w2/stack1024 | w2/stacked | -2.12 | [-4.22, -0.01] | [-33.27, +29.02] |
| w2/rich512 | w2/stacked | +0.59 | [-1.46, +2.67] | [-26.05, +27.24] |
| w2/rich512-more | w2/stacked | +0.55 | [-1.62, +2.74] | [-25.62, +26.72] |
| w2/stack512-short | w2/stacked | -1.54 | [-3.68, +0.68] | [-20.07, +16.99] |
| w2/stack512-short | w2/stack512 | -2.91 | [-5.09, -0.73] | [-10.85, +5.04] |
| s123/rich512 | s123/stack512 | +2.35 | [+0.15, +4.58] | [-8.63, +13.32] |
| s123/rich512-more | s123/rich512 | -0.75 | [-2.54, +1.09] | [-3.84, +2.35] |
| s123/control | s123/stacked | -3.89 | [-6.18, -1.65] | [-17.30, +9.53] |
| s123/stack512 | s123/stacked | +1.70 | [-0.48, +3.85] | [-9.24, +12.64] |
| s123/stack1024 | s123/stacked | +0.73 | [-1.41, +2.88] | [-21.11, +22.56] |
| s123/rich512 | s123/stacked | +4.04 | [+1.71, +6.43] | [+0.85, +7.24] |
| s123/rich512-more | s123/stacked | +3.30 | [+0.89, +5.72] | [+0.24, +6.35] |
| s123/stack512-short | s123/stacked | +6.03 | [+3.78, +8.28] | [-8.26, +20.32] |
| s123/stack512-short | s123/stack512 | +4.33 | [+2.02, +6.61] | [-3.35, +12.01] |
| cut10/reallocate | full/control | +5.17 | [+2.89, +7.38] | [-14.98, +25.32] |
| cut10/reallocate | full/rich512 | +6.72 | [+4.44, +9.08] | [-6.85, +20.29] |
| cut10/reallocate | cut10/rich512 | +2.65 | [+0.41, +4.88] | [-15.47, +20.77] |
| cut20/reallocate | full/control | +2.87 | [+0.54, +5.24] | [-3.91, +9.66] |
| cut20/reallocate | full/rich512 | +4.42 | [+2.03, +6.80] | [-2.77, +11.62] |
| cut20/reallocate | cut20/rich512 | -2.06 | [-4.32, +0.22] | [-7.14, +3.03] |

The two cuts use one matched pretraining block. The reallocated arms beat the contemporaneous full-length controls, which scored 34.17% (control SFT) and 32.62% (rich512). Cut10 gained +2.65 pp from the larger rich512 parent on its own base, while the corresponding cut20 contrast was −2.06 pp. The reallocated arms both scored below the 40.20% W2 stacked reference with different base lineages.

## Validation-selected checkpoints

- w2/control, tail 50, 39.10%.
- w2/stack512, tail 50, 42.22%.
- w2/stack1024, tail 100, 40.14%.
- w2/rich512, tail 75, 40.79%.
- w2/rich512-more, tail 75, 40.75%.
- s123/control, tail 75, 35.04%.
- s123/stack512, tail 100, 40.84%.
- s123/stack1024, tail 50, 40.86%.
- s123/rich512, tail 75, 42.97%.
- s123/rich512-more, tail 50, 42.56%.
- w2/stacked, tail 100, 41.50%.
- w2/stack512-short, tail 100, 42.52%.
- s123/stacked, tail 100, 40.01%.
- s123/stack512-short, tail 100, 45.40%.
- full/control, tail 100, 34.58%.
- full/rich512, tail 100, 35.15%.
- cut10/control, tail 75, 32.92%.
- cut10/rich512, tail 100, 38.89%.
- cut10/reallocate, tail 75, 39.34%.
- cut20/control, tail 50, 36.95%.
- cut20/rich512, tail 75, 39.10%.
- cut20/reallocate, tail 100, 37.96%.

## Reproduction and collection

Stage the runner at `$SCRATCH_ROOT/runner` in a fresh Kuma root. Run `bash "$SCRATCH_ROOT/runner/prepare.sh"` and then `bash "$SCRATCH_ROOT/runner/submit.sh" all`. Preflight checks the protected evaluator and frozen trainer against archived hashes and records fresh SHA-256 hashes for the input checkpoints, tokenizer and built SFT artifacts. The collector checks official prediction IDs, configuration, per-subset totals and the saved ledger chain before reporting paired results.

```bash
ssh kuma 'bash /scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runner/collect.sh'
```

The collector reads both study snapshots and writes `jobs.psv` and `results.md` in the supplemental scratch root. Job states and the speed gate distinguish running or queued lineages from optional 1,024 arms skipped by the gate. To reproduce the supplement, stage the expanded runner in a fresh scratch root and call `bash runner/supplement.sh /scratch/bche/cs433-sft-redesign-e4c296a-w38` from that root.
