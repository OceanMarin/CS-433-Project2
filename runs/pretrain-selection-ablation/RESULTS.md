# W12 FineWeb selection ablation

**The seeded random quarter led both ablations at the primary tail-75 endpoint.** The official means over SFT seeds 1, 2 and 42 were **38.51%** for random, **31.36%** for quality only and **29.66%** for markers only. The archived W10 full rule on the same candidate pool scored **37.07%**. Both ablations trailed random on each seed. Both paired item and seed intervals exclude zero for those contrasts, and both intervals include zero for W10 versus random.

At tail 100, the means were 33.78% for random, 33.53% for quality only, 31.15% for markers only and 40.26% for the full rule. The full-rule comparison changes direction between the two measured tails. Each arm has one pretrained base and these are all three SFT seeds.

Jed corpus `42589105`, Kuma pretraining `5234910`, Kuma Combo B `5234912`. All arms run 6,977 d12 updates at 524,288 positions per update, warmdown 0.25 and a 20/40/40 selected FineWeb/FineMath/CodeParrot mixture. Combo B uses the W10 double-pass parent and tail wrapper with seeds 1, 2 and 42.

Scratch root `/scratch/bche/cs433-pretrain-selection-ablation-aa54e4a`. All 18 new evaluated lineages passed the strict 3e18 FLOP ledger check.

## FineWeb selection and corpus audit

The same 10 locked FineWeb shards provided 10,408,792 unique eligible documents. Each arm selected 2,602,198 documents. The selector replayed the full rule's original membership SHA-256 before producing the ablations. Random uses PCG64 seed 43312 and sampling without replacement. The three arms each report zero data FLOPs.

Arithmetic expressions allow spaces or tabs around the operator and equals sign. The operator set is `+ - * / x`. The digit fraction is the per-document share of ASCII digits among Unicode characters, averaged over documents. Both metrics describe entire selected documents before course decontamination and splitting.

| Selection | Arithmetic documents | Arithmetic share | Mean digit fraction | W10 overlap | W10 overlap share |
|---|---:|---:|---:|---:|---:|
| markers | 6,084 | 0.234% | 1.391% | 1,203,199 | 46.238% |
| quality | 982 | 0.038% | 0.700% | 1,869,885 | 71.858% |
| random | 1,701 | 0.065% | 1.165% | 650,087 | 24.982% |
| W10 full rule | 5,243 | 0.201% | 0.942% | 2,602,198 | 100.000% |

| Arm | Train docs | Held-out docs | Course duplicates removed | Course decontamination removals | BPE train tokens with BOS |
|---|---:|---:|---:|---:|---:|
| markers | 2,600,192 | 2,000 | 6,056 | 0 | 2,429,095,500 |
| quality | 2,600,185 | 2,000 | 7,661 | 0 | 2,180,385,278 |
| random | 2,600,194 | 2,000 | 6,442 | 0 | 1,805,902,005 |

The marker-only threshold was 0. The selector uses digest order at tied scores. An exact identity scan found zero shared BPB holdout documents in each training source.

## Matched held-out base loss

Each BPB uses 10,485,760 packed positions. The source fingerprints and ordered token digests match across all models.

| Base | FineWeb BPB | FineMath BPB | CodeParrot BPB |
|---|---:|---:|---:|
| markers | 1.047732 | 0.684307 | 0.454424 |
| quality | 1.056849 | 0.691603 | 0.467119 |
| random | 1.035788 | 0.688163 | 0.462822 |
| W10 full rule | 1.048633 | 0.688098 | 0.463769 |
| W2 unfiltered 20/40/40 | 1.037056 | 0.687964 | 0.463071 |
| FineWeb-only reference | 0.968980 | 1.397453 | 1.482332 |

## Official validation and training ledger

| Arm | Tail update | Seed | Kuma task | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| markers | 75 | 1 | `5234912_0` | 31.9729% | 72/200 | 51/147 | 110/200 | 2/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| markers | 75 | 2 | `5234912_1` | 26.7926% | 41/200 | 47/147 | 105/200 | 2/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| markers | 75 | 42 | `5234912_2` | 30.2128% | 47/200 | 53/147 | 116/200 | 3/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| quality | 75 | 1 | `5234912_3` | 35.3276% | 79/200 | 55/147 | 120/200 | 4/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| quality | 75 | 2 | `5234912_4` | 28.1821% | 54/200 | 39/147 | 114/200 | 2/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| quality | 75 | 42 | `5234912_5` | 30.5570% | 81/200 | 34/147 | 115/200 | 1/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| random | 75 | 1 | `5234912_6` | 40.7971% | 125/200 | 51/147 | 121/200 | 5/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| random | 75 | 2 | `5234912_7` | 35.7272% | 101/200 | 45/147 | 117/200 | 3/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| random | 75 | 42 | `5234912_8` | 38.9976% | 121/200 | 51/147 | 115/200 | 3/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| markers | 100 | 1 | `5234912_0` | 30.1777% | 72/200 | 40/147 | 115/200 | 0/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| markers | 100 | 2 | `5234912_1` | 29.2519% | 70/200 | 40/147 | 103/200 | 3/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| markers | 100 | 42 | `5234912_2` | 34.0224% | 77/200 | 51/147 | 117/200 | 4/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| quality | 100 | 1 | `5234912_3` | 37.1022% | 113/200 | 45/147 | 116/200 | 3/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| quality | 100 | 2 | `5234912_4` | 31.2781% | 73/200 | 45/147 | 116/200 | 0/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| quality | 100 | 42 | `5234912_5` | 32.2229% | 75/200 | 46/147 | 118/200 | 1/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| random | 100 | 1 | `5234912_6` | 34.9279% | 85/200 | 50/147 | 122/200 | 2/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| random | 100 | 2 | `5234912_7` | 33.1939% | 85/200 | 57/147 | 103/200 | 0/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| random | 100 | 42 | `5234912_8` | 33.2127% | 91/200 | 48/147 | 105/200 | 2/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |

| Selection | Tail update | Mean official | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|---:|---:|
| markers | 75 | 29.66% | 2.63 | 26.67% | 34.24% | 55.17% | 2.56% |
| quality | 75 | 31.36% | 3.64 | 35.67% | 29.02% | 58.17% | 2.56% |
| random | 75 | 38.51% | 2.57 | 57.83% | 33.33% | 58.83% | 4.03% |
| W10 full rule | 75 | 37.07% | 3.09 | 57.50% | 30.39% | 57.83% | 2.56% |
| W2 unfiltered 20/40/40 | 75 | 28.56% | 1.67 | 26.50% | 29.48% | 55.33% | 2.93% |
| FineWeb-only reference | 75 | 28.68% | 0.73 | 25.00% | 31.29% | 57.33% | 1.10% |
| markers | 100 | 31.15% | 2.53 | 36.50% | 29.71% | 55.83% | 2.56% |
| quality | 100 | 33.53% | 3.13 | 43.50% | 30.84% | 58.33% | 1.47% |
| random | 100 | 33.78% | 1.00 | 43.50% | 35.15% | 55.00% | 1.47% |
| W10 full rule | 100 | 40.26% | 3.03 | 62.83% | 33.56% | 59.50% | 5.13% |
| W2 unfiltered 20/40/40 | 100 | 29.97% | 3.58 | 25.17% | 33.11% | 58.67% | 2.93% |
| FineWeb-only reference | 100 | 30.28% | 4.57 | 30.50% | 32.20% | 57.33% | 1.10% |

## Validation-selected peaks

| Selection | Best measured tail by three-seed mean | Mean official | Best individual evaluation |
|---|---:|---:|---|
| markers | 100 | 31.15% | 34.02% (seed 42, tail 100) |
| quality | 100 | 33.53% | 37.10% (seed 1, tail 100) |
| random | 75 | 38.51% | 40.80% (seed 1, tail 75) |
| W10 full rule | 100 | 40.26% | 43.53% (seed 42, tail 100) |
| W2 unfiltered 20/40/40 | 100 | 29.97% | 34.09% (seed 1, tail 100) |
| FineWeb-only reference | 100 | 30.28% | 33.47% (seed 1, tail 100) |

## Paired score differences

| Comparison | Tail update | Mean (pp) | Seed differences (pp) | Item 95% CI (pp) | SFT seed 95% CI (pp) |
|---|---:|---:|---|---|---|
| markers vs W10 full rule | 75 | -7.41 | -2.58, -13.73, -5.92 | [-9.67, -5.11] | [-21.62, +6.80] |
| markers vs W2 unfiltered 20/40/40 | 75 | +1.10 | +5.28, -2.31, +0.32 | [-1.00, +3.20] | [-8.47, +10.67] |
| markers vs FineWeb-only reference | 75 | +0.98 | +2.72, -2.13, +2.35 | [-1.15, +3.15] | [-5.73, +7.68] |
| quality vs W10 full rule | 75 | -5.72 | +0.77, -12.34, -5.58 | [-7.85, -3.57] | [-22.00, +10.57] |
| quality vs W2 unfiltered 20/40/40 | 75 | +2.80 | +8.64, -0.92, +0.66 | [+0.58, +5.00] | [-9.92, +15.51] |
| quality vs FineWeb-only reference | 75 | +2.67 | +6.07, -0.74, +2.69 | [+0.47, +4.92] | [-5.79, +11.13] |
| random vs W10 full rule | 75 | +1.44 | +6.24, -4.80, +2.86 | [-0.77, +3.63] | [-12.61, +15.48] |
| random vs W2 unfiltered 20/40/40 | 75 | +9.95 | +14.11, +6.63, +9.10 | [+7.71, +12.21] | [+0.48, +19.41] |
| random vs FineWeb-only reference | 75 | +9.83 | +11.54, +6.80, +11.14 | [+7.64, +12.02] | [+3.30, +16.35] |
| markers vs random | 75 | -8.85 | -8.82, -8.93, -8.78 | [-11.09, -6.67] | [-9.04, -8.66] |
| quality vs random | 75 | -7.15 | -5.47, -7.55, -8.44 | [-9.31, -4.98] | [-10.94, -3.37] |
| markers vs quality | 75 | -1.70 | -3.35, -1.39, -0.34 | [-3.91, +0.54] | [-5.49, +2.10] |
| W10 full rule vs random | 75 | -1.44 | -6.24, +4.80, -2.86 | [-3.64, +0.77] | [-15.48, +12.61] |
| markers vs W10 full rule | 100 | -9.10 | -9.51, -8.30, -9.51 | [-11.37, -6.88] | [-10.85, -7.36] |
| markers vs W2 unfiltered 20/40/40 | 100 | +1.18 | -3.91, +1.58, +5.88 | [-0.99, +3.42] | [-11.00, +13.37] |
| markers vs FineWeb-only reference | 100 | +0.87 | -3.29, -3.08, +8.97 | [-1.30, +3.07] | [-16.56, +18.30] |
| quality vs W10 full rule | 100 | -6.72 | -2.58, -6.27, -11.31 | [-8.99, -4.46] | [-17.60, +4.16] |
| quality vs W2 unfiltered 20/40/40 | 100 | +3.57 | +3.01, +3.61, +4.08 | [+1.50, +5.64] | [+2.25, +4.89] |
| quality vs FineWeb-only reference | 100 | +3.25 | +3.63, -1.05, +7.17 | [+1.07, +5.46] | [-6.99, +13.49] |
| random vs W10 full rule | 100 | -6.48 | -4.76, -4.35, -10.32 | [-8.83, -4.19] | [-14.76, +1.80] |
| random vs W2 unfiltered 20/40/40 | 100 | +3.81 | +0.84, +5.53, +5.07 | [+1.61, +5.98] | [-2.61, +10.23] |
| random vs FineWeb-only reference | 100 | +3.50 | +1.46, +0.87, +8.16 | [+1.28, +5.76] | [-6.57, +13.56] |
| markers vs random | 100 | -2.63 | -4.75, -3.94, +0.81 | [-4.87, -0.37] | [-10.09, +4.83] |
| quality vs random | 100 | -0.24 | +2.17, -1.92, -0.99 | [-2.42, +1.95] | [-5.57, +5.08] |
| markers vs quality | 100 | -2.38 | -6.92, -2.03, +1.80 | [-4.66, -0.08] | [-13.25, +8.48] |
| W10 full rule vs random | 100 | +6.48 | +4.76, +4.35, +10.32 | [+4.14, +8.83] | [-1.80, +14.76] |

Item intervals resample matching validation IDs within each subset. Seed intervals pair the three SFT seeds with fixed bases and validation items. Each selection has one pretraining seed. W2 originally used four FineWeb shards and its Combo B wrapper used a different parent training order for SFT seed 42. The FineWeb-only reference differs in mixture and warmdown. The W12 arms and W10 full rule share the candidate pool, mixture weights, warmdown and SFT wrapper.

[Scheduler receipts](evidence/scheduler.psv) · [Jed receipt](evidence/jed.psv) · [Selection receipt](evidence/selection/selection.json) · [Compute and provenance](evidence/preflight.json)

## Reproduction

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-selection-ablation-aa54e4a/runner/collect.sh'
```

The collector writes `/scratch/bche/cs433-pretrain-selection-ablation-aa54e4a/RESULTS.md` and `compact-evidence.tar.gz`.
