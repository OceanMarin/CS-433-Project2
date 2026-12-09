# W10 FineWeb selection at full pretraining budget

**The rule arm reached 40.26% mean official validation at tail update 100**, +9.97 percentage points versus the FineWeb-only reference. The three lineages each spent 2.970842955651219e+18 training FLOPs. The detailed tables show both tail checkpoints for all seeds.

Jed preparation `42576040`, Kuma pretraining `5230728` and Combo B `5230730`. Both arms use 6,977 d12 updates, 20% selected FineWeb, 40% W2 FineMath and 40% W2 CodeParrot. Both rank the same ten candidate shards and select the top quarter of unique eligible documents. The loader's consumed source positions depend on packing.

The rule scores English confidence, length, math and code markers and excessive digit and symbol density. The hashed unigram/bigram logistic scorer starts at zero and trains on 16,000 FineWeb negatives and 8,000 positives each from FineMath and CodeParrot. All labeled samples come from the first already-built training Parquet in their respective source. Three seeded SGD epochs use only these catalog texts. Both scorers rank whole documents and break ties by SHA-256. The course pipeline builds the selected sources.

## Selection and decontamination

| Arm | Raw rows | Selected unique docs | Exact duplicates removed | Course decontamination removals | Train docs | Held-out docs | BPE train tokens with BOS | Capacity capped at 1,025 | Data FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule | 10,436,294 | 2,602,198 | 7,205 | 0 | 2,600,183 | 2,000 | 2,494,297,217 | 1,764,321,588 | 0 |
| model | 10,436,294 | 2,602,198 | 5,598 | 0 | 2,600,186 | 2,000 | 1,843,692,755 | 1,168,898,868 | 6.7046123e+09 |

The selected sets overlap by 411,556 unique documents. The shared held-out identity check rejected 2,013 raw rows before scoring. An exact scan found zero protected identities in either selected training source. The model-based count includes 86,177,781 estimated fit FLOPs and 6,618,434,484 estimated sparse scoring FLOPs.

## Held-out base loss

| Base | FineWeb BPB | FineMath BPB | CodeParrot BPB |
|---|---:|---:|---:|
| FineWeb-only reference | 0.968980 | 1.397453 | 1.482332 |
| rule | 1.048633 | 0.688098 | 0.463769 |
| model | 1.066784 | 0.684744 | 0.455224 |
| W2 unfiltered 20/40/40 d12 | 1.037056 | 0.687964 | 0.463071 |

All rows use 10,485,760 identically ordered packed positions per source. Final source counts below are from rank zero before packing.

| Arm | Source | Tokens before packing | Final loader epoch |
|---|---|---:|---:|
| rule | fineweb_selection_rule | 478,426,074 | 1 |
| rule | finemath_fullbudget | 956,656,924 | 3 |
| rule | codeparrot_fullbudget | 956,699,734 | 2 |
| model | fineweb_selection_model | 495,439,048 | 2 |
| model | finemath_fullbudget | 991,053,343 | 3 |
| model | codeparrot_fullbudget | 991,604,111 | 3 |

## Official validation and training ledger

| Arm | Tail update | Seed | Kuma task | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Pretrain FLOPs | SFT FLOPs | Total FLOPs |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rule | 75 | 1 | `5230730_0` | 34.5572% | 94/200 | 44/147 | 116/200 | 3/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| rule | 75 | 2 | `5230730_1` | 40.5223% | 136/200 | 46/147 | 119/200 | 3/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| rule | 75 | 42 | `5230730_2` | 36.1327% | 115/200 | 44/147 | 112/200 | 1/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| model | 75 | 1 | `5230730_3` | 34.3828% | 71/200 | 54/147 | 124/200 | 3/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| model | 75 | 2 | `5230730_4` | 33.4467% | 89/200 | 41/147 | 114/200 | 4/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| model | 75 | 42 | `5230730_5` | 39.2230% | 111/200 | 56/147 | 120/200 | 3/91 | 2.83071698753185e+18 | 1.38224149876703e+17 | 2.96894113740856e+18 |
| rule | 100 | 1 | `5230730_0` | 39.6866% | 107/200 | 48/147 | 132/200 | 6/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| rule | 100 | 2 | `5230730_1` | 37.5470% | 109/200 | 46/147 | 120/200 | 4/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| rule | 100 | 42 | `5230730_2` | 43.5326% | 161/200 | 54/147 | 105/200 | 4/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| model | 100 | 1 | `5230730_3` | 34.4380% | 89/200 | 48/147 | 119/200 | 1/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| model | 100 | 2 | `5230730_4` | 30.4627% | 68/200 | 43/147 | 115/200 | 1/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |
| model | 100 | 42 | `5230730_5` | 33.2170% | 95/200 | 42/147 | 107/200 | 3/91 | 2.83071698753185e+18 | 1.40125968119366e+17 | 2.97084295565122e+18 |

The ledgers contain zero RL FLOPs. The fixed Combo B recipe uses a 1,742-update double-pass parent with a 2,220-update schedule and a 100-update tail with a 150-update schedule.

| Arm | Tail update | Mean official | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|---:|---:|
| FineWeb-only reference | 75 | 28.68% | 0.73 | 25.00% | 31.29% | 57.33% | 1.10% |
| rule | 75 | 37.07% | 3.09 | 57.50% | 30.39% | 57.83% | 2.56% |
| model | 75 | 35.68% | 3.10 | 45.17% | 34.24% | 59.67% | 3.66% |
| W2 unfiltered 20/40/40 d12 | 75 | 28.56% | 1.67 | 26.50% | 29.48% | 55.33% | 2.93% |
| FineWeb-only reference | 100 | 30.28% | 4.57 | 30.50% | 32.20% | 57.33% | 1.10% |
| rule | 100 | 40.26% | 3.03 | 62.83% | 33.56% | 59.50% | 5.13% |
| model | 100 | 32.71% | 2.04 | 42.00% | 30.16% | 56.83% | 1.83% |
| W2 unfiltered 20/40/40 d12 | 100 | 29.97% | 3.58 | 25.17% | 33.11% | 58.67% | 2.93% |

## Paired score differences

| Comparison | Tail update | Mean (pp) | Seed differences (pp) | Item 95% CI (pp) | SFT seed 95% CI (pp) |
|---|---:|---:|---|---|---|
| rule vs FineWeb-only reference | 75 | +8.39 | +5.30, +11.60, +8.27 | [+6.15, +10.59] | [+0.56, +16.22] |
| model vs FineWeb-only reference | 75 | +7.00 | +5.13, +4.52, +11.36 | [+4.84, +9.19] | [-2.40, +16.41] |
| model vs rule | 75 | -1.39 | -0.17, -7.08, +3.09 | [-3.58, +0.88] | [-14.28, +11.51] |
| rule vs W2 unfiltered | 75 | +8.51 | +7.87, +11.42, +6.24 | [+6.25, +10.79] | [+1.92, +15.10] |
| model vs W2 unfiltered | 75 | +7.12 | +7.69, +4.35, +9.33 | [+4.92, +9.36] | [+0.82, +13.43] |
| rule vs FineWeb-only reference | 100 | +9.97 | +6.22, +5.22, +18.48 | [+7.69, +12.30] | [-8.37, +28.32] |
| model vs FineWeb-only reference | 100 | +2.42 | +0.97, -1.86, +8.16 | [+0.23, +4.69] | [-10.42, +15.27] |
| model vs rule | 100 | -7.55 | -5.25, -7.08, -10.32 | [-9.83, -5.27] | [-13.92, -1.18] |
| rule vs W2 unfiltered | 100 | +10.29 | +5.60, +9.88, +15.39 | [+8.05, +12.57] | [-1.90, +22.47] |
| model vs W2 unfiltered | 100 | +2.74 | +0.35, +2.80, +5.07 | [+0.43, +5.05] | [-3.12, +8.60] |

The item intervals are paired across matching validation IDs and stratified by subset. The seed intervals pair three SFT seeds with fixed bases and validation items. There is one pretraining seed per arm. The FineWeb-only reference also differs in mixture and warmdown. The two W10 arms share these settings. Comparing selected FineWeb to W2's unfiltered d12 arm also changes the number of candidate source shards.

W2's Combo B wrapper leaves the original parent training order in place at seed 42. W10 follows the shuffle used by the archived FineWeb-only Combo B parent at that seed. W2 deltas include this seed-42 SFT order difference.

[Scheduler receipts](evidence/scheduler.psv) · [Selection receipt](evidence/selection/selection.json) · [Corpus capacity](evidence/capacity.json) · [Compute and provenance](evidence/preflight.json)
