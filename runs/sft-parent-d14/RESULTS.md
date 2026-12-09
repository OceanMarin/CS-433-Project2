# W28 parent SFT recipes on the fixed W2 d14 base

**The 256-position parent led at tail 75 with 40.24%, up 3.44 percentage points over the same-array control.** The shorter LR horizon reached 39.58% (+2.79 pp), and the rebalanced mixture reached 32.27% (−4.52 pp). The paired item intervals favor SL256 and Horizon, while all three paired seed intervals span zero. SL256 gained 10.00 pp on Arithmetic and 5.50 pp on Python Math relative to the same-array control.

| Parent arm | Tail-75 mean | Seed SD (pp) | Δ vs control (pp) | Paired item 95% CI (pp) | Paired seed 95% CI (pp) |
|---|---:|---:|---:|---|---|
| Control | 36.79% | 4.23 | — | — | — |
| Rebalance | 32.27% | 6.76 | −4.52 | [−6.72, −2.34] | [−18.89, +9.84] |
| Horizon | 39.58% | 0.94 | +2.79 | [+0.66, +4.89] | [−7.18, +12.76] |
| SL256 | 40.24% | 1.20 | +3.44 | [+1.21, +5.68] | [−4.10, +10.98] |

The archived W2 recipe averaged 39.55% at tail 75, 2.76 pp above this array's control. SL256 led the archived recipe by 0.68 pp, with paired item and seed intervals [−1.58, +2.95] and [−4.39, +5.76]. Horizon led it by 0.03 pp. The primary comparison therefore supports taking SL256 forward for an independent matched repeat with the same predeclared tail-75 endpoint, while retaining the archived recipe as the reference for ongoing pretraining comparisons. [Historical final SFT](../sft-final-d14/RESULTS.md)

Rebalance increased MBPP's share of parent assistant targets from 0.57% to 2.89% and GSM8K's from 4.95% to 28.71%. TinyGSM's share fell from 69.20% to 19.58%. Despite this shift, the arm scored 1.10 pp lower on MBPP Easy and 8.16 pp lower on GSM8K Easy. The trial combines row selection and weight changes, so it measures the effect of the combined recipe.

## Design

| Arm | Parent mixture (catalog passes) | Schedule horizon | Positions × sequences per update | Intervention |
|---|---|---:|---:|---|
| Control | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | 2,220 | 192 × 512 | Archived parent recipe rerun |
| Rebalance | `gsm8k:72,mbpp:192,tinygsm:3,metamathqa:3` | 2,220 | 192 × 512 | More GSM8K and complete MBPP, less TinyGSM, and complete-only code conversations |
| Horizon | Control | 1,416 | 192 × 512 | Finish the same linear warmdown within the available parent updates |
| SL256 | Control | 2,220 | 256 × 384 | Retain more of long questions and answers at matched positions per update |

- **Rebalance.** TinyGSM accounted for about 69% of historical consumed parent assistant targets, and MBPP accounted for 0.57%. The relative pass counts are 24/64/1/1, up from 8/16 for GSM8K/MBPP and down from 2 for TinyGSM. The common factor of three makes the built mixture long enough for the fixed update cap. Using W20's assistant-end selection at 193 rendered IDs retains 346 of 446 MBPP and 88,810 of 300,000 TinyGSM *training* rows. This arm jointly tests mixture weights and selection, so its contrast estimates their combined effect. More GSM8K supplies calculator traces, and the reweighted complete MBPP rows increase exposure to complete function implementations.
- **Horizon.** With the trainer's default 50% warmdown, the historical schedule starts decaying around update 1,110 and stops around 72% of its initial LR multiplier at the cap. The shorter horizon starts decaying around update 708 and reaches approximately zero by update 1,416. The initial optimizer and LR settings match the control.
- **SL256.** The W2 cutoff census found 100 MBPP and 211,190 TinyGSM conversations clipped at 192 positions, versus 46 and 102,823 at 256. GSM8K clipping falls from 2,420 to 809 rows. The larger window reduces truncation and changes packing. A microbatch of 24 × 256 matches 32 × 192 at 6,144 positions, with 16 microbatches per update in either geometry. [Cutoff census](../failure-analysis-d14/RESULTS.md)

Each arm runs a new parent with 1,416 updates, fresh optimizer and initial LR fraction 0.8. Each then runs the unchanged final tail on SFT seeds 1, 2 and 42, using 192 positions, `gsm8k:16,mbpp:8,tinygsm:0.125`, a fresh optimizer and LR fraction 0.4, and 100 updates on the 150-step schedule. The official evaluator scores checkpoints 50, 75 and 100 against the 638 validation items, with equal subset weights. The report pairs each arm with the same-array control by seed and validation item, reports seed and item intervals, and lists validation-selected peaks separately. No RL or model-based data selection is used.

## Provenance and compute

- Scratch root is `/scratch/bche/cs433-sft-parent-d14-w28`.
- W2 weights are `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14/model_004737.pt`, SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`.
- The preflight checks frozen trainer and evaluator checksums, the base and SFT fingerprints, and a lower bound on rendered mixture size for Rebalance. Exact selected-index digests, the expected evaluator config, and the compute ledger are in scratch `preflight.json`. Scratch `inputs.sha256` records the weights, tokenizer and catalog artifacts.
- The array task index is `seed_index * 4 + arm_index`, using the arm order in the table. All 12 tasks of array `5237043` completed with exit code `0:0` on one L40S each, with wall times from 30:58 to 32:24.
- The CPU preflight confirmed 1,543,689 rows after repeating the Rebalance mixture. The partial rendered-token census proved a lower bound of 139,949,337 IDs, above the 139,948,932 IDs required to cover the parent cap including prefetch and the packing buffer. On the archived W2 tail-75 receipts, the report's ledger and per-item verifiers recovered the 39.55% three-seed mean.
- The collector verified the 36 evaluations against the official solver configuration and all 638 per-item receipts per checkpoint. The ledger audit covered all 60 saved checkpoints, including the 12 parent saves and the unevaluated tail-25 saves. The [catalog staging directory](catalog/) holds the 108 original evaluation, prediction, and checkpoint metadata files for the 36 scored checkpoints, with W28-prefixed recipe names.

The preflight uses `GPT.estimate_flops()` with W2's saved model configuration. Training sequence length changes the packing geometry, with 98,304 positions per SFT update and 112,021,697,986,560 FLOPs per update for all arms. Collection verifies inherited stages and actual checkpoint ledger values.

| Stage | Exact cumulative training FLOPs |
|---|---:|
| W2 pretraining | 2,830,116,177,932,451,840 |
| Parent at 1,416 | 2,988,738,902,281,420,800 |
| Tail 25 | 2,991,539,444,731,084,800 |
| Tail 50 | 2,994,339,987,180,748,800 |
| Tail 75 | 2,997,140,529,630,412,800 |
| Tail 100 | 2,999,941,072,080,076,800 |

## Secondary endpoints

The item intervals use 20,000 subset-stratified resamples of paired predictions. Seed intervals are paired t intervals across the three SFT seeds.

| Arm | Tail | Mean | Seed SD (pp) | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ vs control (pp) | Item 95% CI (pp) | Seed 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| control | 50 | 37.52% | 4.41 | 48.17% | 34.47% | 64.17% | 3.30% | — | — | — |
| control | 100 | 36.01% | 4.17 | 47.67% | 30.39% | 62.33% | 3.66% | — | — | — |
| rebalance | 50 | 32.13% | 3.16 | 39.33% | 26.30% | 60.67% | 2.20% | -5.40 | [-7.56, -3.29] | [-19.57, +8.78] |
| rebalance | 100 | 33.62% | 7.14 | 41.17% | 28.57% | 62.17% | 2.56% | -2.39 | [-4.55, -0.29] | [-14.75, +9.96] |
| horizon | 50 | 39.26% | 1.07 | 51.67% | 36.96% | 64.00% | 4.40% | +1.73 | [-0.51, +3.99] | [-9.24, +12.70] |
| horizon | 100 | 39.75% | 0.74 | 54.33% | 35.83% | 63.33% | 5.49% | +3.74 | [+1.70, +5.80] | [-8.46, +15.93] |
| sl256 | 50 | 39.73% | 3.09 | 55.17% | 34.24% | 65.83% | 3.66% | +2.20 | [+0.10, +4.37] | [-1.85, +6.25] |
| sl256 | 100 | 40.37% | 4.25 | 54.67% | 35.60% | 66.83% | 4.40% | +4.36 | [+2.23, +6.51] | [-5.53, +14.26] |

## Validation-selected peaks

Each arm's peak was selected from the three scored tail checkpoints on this validation suite.

- control — best fixed checkpoint by mean is tail 50 at 37.52%.
- rebalance — best fixed checkpoint by mean is tail 100 at 33.62%.
- horizon — best fixed checkpoint by mean is tail 100 at 39.75%.
- sl256 — best fixed checkpoint by mean is tail 100 at 40.37%.
- Best individual checkpoint across recipes is sl256, seed 42, tail 100 at 44.63%.

## Individual official scores and exact lineage FLOPs

| Arm | Seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 1 | 50 | 32.62% | 33.50% | 34.69% | 59.00% | 3.30% | 2,994,339,987,180,748,800 |
| control | 1 | 75 | 31.96% | 33.50% | 32.65% | 59.50% | 2.20% | 2,997,140,529,630,412,800 |
| control | 1 | 100 | 31.70% | 35.00% | 27.89% | 59.50% | 4.40% | 2,999,941,072,080,076,800 |
| control | 2 | 50 | 38.77% | 54.50% | 31.29% | 66.00% | 3.30% | 2,994,339,987,180,748,800 |
| control | 2 | 75 | 39.83% | 50.50% | 37.41% | 67.00% | 4.40% | 2,997,140,529,630,412,800 |
| control | 2 | 100 | 40.02% | 55.00% | 34.69% | 66.00% | 4.40% | 2,999,941,072,080,076,800 |
| control | 42 | 50 | 41.18% | 56.50% | 37.41% | 67.50% | 3.30% | 2,994,339,987,180,748,800 |
| control | 42 | 75 | 38.59% | 53.00% | 36.05% | 62.00% | 3.30% | 2,997,140,529,630,412,800 |
| control | 42 | 100 | 36.32% | 53.00% | 28.57% | 61.50% | 2.20% | 2,999,941,072,080,076,800 |
| rebalance | 1 | 50 | 31.53% | 41.50% | 26.53% | 57.00% | 1.10% | 2,994,339,987,180,748,800 |
| rebalance | 1 | 75 | 29.17% | 35.00% | 24.49% | 55.00% | 2.20% | 2,997,140,529,630,412,800 |
| rebalance | 1 | 100 | 30.70% | 35.00% | 27.21% | 59.50% | 1.10% | 2,999,941,072,080,076,800 |
| rebalance | 2 | 50 | 35.54% | 49.00% | 22.45% | 68.50% | 2.20% | 2,994,339,987,180,748,800 |
| rebalance | 2 | 75 | 40.02% | 66.00% | 27.89% | 64.00% | 2.20% | 2,997,140,529,630,412,800 |
| rebalance | 2 | 100 | 41.75% | 68.50% | 27.21% | 68.00% | 3.30% | 2,999,941,072,080,076,800 |
| rebalance | 42 | 50 | 29.31% | 27.50% | 29.93% | 56.50% | 3.30% | 2,994,339,987,180,748,800 |
| rebalance | 42 | 75 | 27.61% | 22.00% | 29.25% | 57.00% | 2.20% | 2,997,140,529,630,412,800 |
| rebalance | 42 | 100 | 28.40% | 20.00% | 31.29% | 59.00% | 3.30% | 2,999,941,072,080,076,800 |
| horizon | 1 | 50 | 38.78% | 57.00% | 33.33% | 61.50% | 3.30% | 2,994,339,987,180,748,800 |
| horizon | 1 | 75 | 39.37% | 57.00% | 34.69% | 62.50% | 3.30% | 2,997,140,529,630,412,800 |
| horizon | 1 | 100 | 40.47% | 56.50% | 35.37% | 64.50% | 5.49% | 2,999,941,072,080,076,800 |
| horizon | 2 | 50 | 40.48% | 52.00% | 37.41% | 67.00% | 5.49% | 2,994,339,987,180,748,800 |
| horizon | 2 | 75 | 40.61% | 57.50% | 36.73% | 60.50% | 7.69% | 2,997,140,529,630,412,800 |
| horizon | 2 | 100 | 38.98% | 51.50% | 36.73% | 60.00% | 7.69% | 2,999,941,072,080,076,800 |
| horizon | 42 | 50 | 38.51% | 46.00% | 40.14% | 63.50% | 4.40% | 2,994,339,987,180,748,800 |
| horizon | 42 | 75 | 38.76% | 50.00% | 39.46% | 64.50% | 1.10% | 2,997,140,529,630,412,800 |
| horizon | 42 | 100 | 39.79% | 55.00% | 35.37% | 65.50% | 3.30% | 2,999,941,072,080,076,800 |
| sl256 | 1 | 50 | 36.66% | 51.00% | 33.33% | 59.00% | 3.30% | 2,994,339,987,180,748,800 |
| sl256 | 1 | 75 | 38.86% | 52.50% | 36.73% | 64.00% | 2.20% | 2,997,140,529,630,412,800 |
| sl256 | 1 | 100 | 36.13% | 42.00% | 37.41% | 64.00% | 1.10% | 2,999,941,072,080,076,800 |
| sl256 | 2 | 50 | 39.69% | 55.00% | 31.97% | 68.50% | 3.30% | 2,994,339,987,180,748,800 |
| sl256 | 2 | 75 | 41.02% | 55.00% | 31.29% | 74.50% | 3.30% | 2,997,140,529,630,412,800 |
| sl256 | 2 | 100 | 40.37% | 54.50% | 35.37% | 65.00% | 6.59% | 2,999,941,072,080,076,800 |
| sl256 | 42 | 50 | 42.83% | 59.50% | 37.41% | 70.00% | 4.40% | 2,994,339,987,180,748,800 |
| sl256 | 42 | 75 | 40.83% | 59.50% | 34.01% | 66.50% | 3.30% | 2,997,140,529,630,412,800 |
| sl256 | 42 | 100 | 44.63% | 67.50% | 34.01% | 71.50% | 5.49% | 2,999,941,072,080,076,800 |

## Consumed parent assistant targets

| Arm | Seed | Total | GSM8K | MBPP | TinyGSM | MetaMathQA |
|---|---:|---:|---:|---:|---:|---:|
| control | 1 | 81,749,552 | 4.95% | 0.57% | 69.16% | 25.32% |
| control | 2 | 81,765,194 | 4.94% | 0.58% | 69.20% | 25.27% |
| control | 42 | 81,756,442 | 4.95% | 0.57% | 69.24% | 25.24% |
| rebalance | 1 | 75,266,328 | 28.65% | 2.88% | 19.56% | 48.90% |
| rebalance | 2 | 75,265,293 | 28.78% | 2.89% | 19.60% | 48.73% |
| rebalance | 42 | 75,256,653 | 28.69% | 2.90% | 19.58% | 48.83% |
| horizon | 1 | 81,749,552 | 4.95% | 0.57% | 69.16% | 25.32% |
| horizon | 2 | 81,765,194 | 4.94% | 0.58% | 69.20% | 25.27% |
| horizon | 42 | 81,756,442 | 4.95% | 0.57% | 69.24% | 25.24% |
| sl256 | 1 | 80,920,281 | 4.43% | 0.51% | 70.09% | 24.97% |
| sl256 | 2 | 80,928,168 | 4.45% | 0.51% | 70.11% | 24.93% |
| sl256 | 42 | 80,894,567 | 4.45% | 0.50% | 70.11% | 24.94% |

## Complete-row selection receipt

```json
{
  "mbpp": {
    "rows": 346,
    "of": 446,
    "sha256": "ed2c4d19b07e58f27da4eec2bf6a5104c017de22214da085b2a77b6287fa2ba2"
  },
  "tinygsm": {
    "rows": 88810,
    "of": 300000,
    "sha256": "d1a3fc600c9ab20e436a9aadf78731ebea69ffa6e5082655812517e5e2759d6f"
  }
}
```

## Slurm receipts

| Array task | State | Exit | Elapsed | Node |
|---|---|---|---|---|
| 5237043_0 | COMPLETED | 0:0 | 00:32:24 | kl017 |
| 5237043_1 | COMPLETED | 0:0 | 00:31:40 | kl007 |
| 5237043_2 | COMPLETED | 0:0 | 00:31:43 | kl017 |
| 5237043_3 | COMPLETED | 0:0 | 00:31:38 | kl018 |
| 5237043_4 | COMPLETED | 0:0 | 00:31:41 | kl007 |
| 5237043_5 | COMPLETED | 0:0 | 00:31:20 | kl018 |
| 5237043_6 | COMPLETED | 0:0 | 00:31:36 | kl003 |
| 5237043_7 | COMPLETED | 0:0 | 00:31:02 | kl009 |
| 5237043_8 | COMPLETED | 0:0 | 00:31:31 | kl016 |
| 5237043_9 | COMPLETED | 0:0 | 00:31:38 | kl016 |
| 5237043_10 | COMPLETED | 0:0 | 00:30:58 | kl018 |
| 5237043_11 | COMPLETED | 0:0 | 00:31:21 | kl003 |

## Reproduction and collection

Copy the study scripts to `runner/` inside a fresh Kuma scratch directory, then run `bash runner/prepare.sh`, `bash runner/submit.sh --test-only`, and `bash runner/submit.sh` from that scratch directory. Collect and render the existing W28 array with:

```sh
ssh kuma 'bash /scratch/bche/cs433-sft-parent-d14-w28/runner/collect.sh'
```

The command writes `results.md` and `job-receipts.psv` in the W28 scratch root. The report checks checkpoint ledgers and the official per-item predictions for each completed lineage and lists outstanding lineages.
