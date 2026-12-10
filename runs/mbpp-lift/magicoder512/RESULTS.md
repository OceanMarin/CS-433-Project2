# W37 Magicoder on the whole-row 512-position stacked recipe

**At the primary tail-75 endpoint, low and high Magicoder scored 43.45% and 43.20% against 38.66% for W38 stack512-short.** The gains were +4.80 and +4.55 pp across seeds 1, 2 and 42. Item intervals excluded zero for both doses. Seed intervals crossed zero, and most of the overall gain came from Arithmetic.

The W37 failure taxonomy found that 711 of 781 archived MBPP Easy failures were wrong answers, runtime exceptions or syntax errors. The catalog MBPP training build has 446 rows. The W37 census found zero supervised targets at 192 positions in 33,823 of 37,784 rows in the whole catalog Magicoder Python build. This study tests whether adding complete Magicoder conversations raises MBPP Easy accuracy at matched compute. [W37 diagnosis](../RESULTS.md)

## Matched control and design

The control is W38's already-submitted **W2 stack512-short** arm, Kuma array `5244026` tasks 3, 4 and 5 for seeds 1, 2 and 42. Its deployed preflight confirms the same W2 base, 512 positions, 1,416-update LR horizon and stop, W38 whole-conversation isolation, strict one-L40S SFT adapter, and unchanged 192-position final tail. Both treatment doses reuse the same control lineages. They train in a separate treatment-only array because the matching W38 control already exists. [W38 exact recipes and array mapping](../../sft-redesign/RESULTS.md)

Each treatment appends an integer number of passes over Magicoder to the W38 control mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The four existing whole-row selections are identical to the control's, and the existing W38 adapter applies the same boundary-isolated attention, embedding handling and rotary reset. Magicoder comes from the frozen, unfiltered `scripts.prepare_data` Python catalog build with fingerprint `bd343186f6f0b3fc79b635a5477bd30f25e3c72a57829f75343e7dfcc6eb301d`. Selection uses only the built training split and the official tokenizer. A row is eligible when the full render fits in 513 IDs, including its assistant end token and the extra ID for the shifted target. The selected conversation text is unchanged. The tail contains the same three sources as W38.

The two doses target approximately 5% and 15% of parent assistant targets in the expanded training pool. Preflight converts those fractions to the nearest integer catalog pass counts. Pool shares describe the full mixture before shuffling, packing, and the fixed update stop. Collection reports the actual consumed Magicoder target count and share for each seed.

The parent uses sequence length 512, microbatch 12 and batch 192. The tail uses sequence length 192, microbatch 32 and batch 512. Each update is 98,304 positions. Both stages use fresh optimizers. Parent LR fraction is 0.8, and the tail keeps the 150-update horizon, LR fraction 0.4 and stop at update 100. Exact total FLOPs across the W2 base, parent and tail are `2,997,140,529,630,412,800` at tail 75 and `2,999,941,072,080,076,800` at tail 100, within the strict 3e18 limit. All GPU runs are SFT only.

The primary endpoint is the official equal-weight validation mean at tail 75 across seeds 1, 2 and 42. The collector also reports all four subsets, paired item and seed intervals, tail 50 and 100, and validation-selected peaks. An MBPP gain accompanied by a lower overall mean loses on the primary objective.

## Catalog census and jobs

The official renderer retained **8,567 of 37,784 Magicoder training rows** (22.67%) at 512 positions. A single pass over those rows contains 3,596,262 rendered IDs and 1,650,732 supervised assistant positions. The control parent pool contains 145,158,224 supervised positions after applying its catalog pass counts.

| Dose | Magicoder catalog passes | Additional assistant positions in the pool | Magicoder share of expanded pool | Treatment tasks |
|---|---:|---:|---:|---|
| Low | 5 | 8,253,660 | 5.38% | `5244068_0–2` |
| High | 16 | 26,411,712 | 15.39% | `5244068_3–5` |

Within each block the tasks follow seed order 1, 2 and 42. Array `5244068` uses one L40S per task, up to two concurrent, with a two-hour time limit per task. The W38 control is in `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38`; treatment receipts and preflight are in `/scratch/bche/cs433-mbpp-lift-w37-magicoder512`.

## Reproduction and collection

The runner lives in `runs/mbpp-lift/magicoder512/` and uses the deployed W38 runner and source bytes read-only. In a fresh Kuma root with this directory staged as `runner/`, run `bash runner/prepare.sh` then `bash runner/submit.sh`.

```sh
ssh kuma 'bash /scratch/bche/cs433-mbpp-lift-w37-magicoder512/runner/collect.sh'
```

## Official validation

| Arm | Tail | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ overall | Paired item 95% CI | Paired seed 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| control | 75 | 38.66% | 44.33% | 40.36% | 65.17% | 4.76% | — | — | — |
| low | 75 | 43.45% | 63.67% | 37.41% | 64.67% | 8.06% | +4.80 pp | [+2.59, +7.00] | [-3.20, +12.80] |
| high | 75 | 43.20% | 66.33% | 33.56% | 64.50% | 8.42% | +4.55 pp | [+2.22, +6.88] | [-1.70, +10.79] |

The low dose consumed 4.79–4.84M Magicoder assistant targets per seed (5.36–5.41%). The high dose consumed 13.06–13.07M (15.40–15.42%). All 27 scored lineages from the treatment and shared control passed the ledger and official evaluation checks. Tail 100 used **2,999,941,072,080,076,800 FLOPs**.

## Validation-selected checkpoints

- control peaked at tail 100 with 42.52%.
- low peaked at tail 50 with 43.70%.
- high peaked at tail 50 with 44.52%.
