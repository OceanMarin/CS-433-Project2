# W46. Calculator exposure in the stacked SFT parent

**Parent gate pending.** `parent-gsm24` swaps about 113,600 available MetaMathQA conversation slots for GSM8K slots in the 1,416-update parent. The complete seed-42 CPU packer replay exposed **3.05×** as many calculator starts, with **1.85% more TinyGSM** and **2.80% more MBPP** assistant targets. The primary checkpoint costs **2,991,539,444,731,084,800 FLOPs** per lineage. Kuma accepted tail array `5252632` with `afterok:5252151`. Each tail task checks the parent gate before training.

## Hypothesis and decision rule

On Kuma, all 12 W40 stacked parent and tail-25 replays reproduced their 7,656 official correctness flags. The six parents received a calculator return on only 1–31 of 200 Arithmetic items and solved 8–30. Their tails received a return on 107–188 items and solved 89–140. Seed 42 received the most tail returns and solved 97. Seed 4 received 154 returns and solved 140. Prioritize more useful calls and measure correctness given a return. W40's tail census found zero negative results in 26,111 visible subtraction calls and 35,673 last-return copies in 37,320 completed targets with visible returns and a marked answer. With these rows, a gain should concentrate on nonnegative computations. Operand and decomposition errors could persist after successful tool initiation. [W40](../arith-trace/RESULTS.md)

GSM8K supplies the only calculator supervision in the stacked mixture. Increasing repeated exposure throughout the parent tests whether the model can learn a reliable trigger before the brief tail. Reducing MetaMathQA removes some competing mental-arithmetic targets while retaining roughly half its nominal dose. TinyGSM and MBPP retain their nominal weights. The contrast estimates the joint substitution of GSM8K for MetaMathQA. W20's short GSM8K addition lost 2.63 overall pp at tail 75, and W26's additions lost 2.85–3.86 pp. W26 increased Arithmetic call coverage by 7.4–8.0 pp while lowering accuracy among called items by 9.5–11.4 pp. W34's longer tails scored below 25. This experiment changes the earlier stage with a fixed tail and keeps the entire GSM8K catalog source. [W20](../sft-tail-interventions/RESULTS.md) · [W26](../sft-arith-format/RESULTS.md) · [W34](../reliability-gate/RESULTS.md)

| Arm | Parent mixture | Tail mixture |
|---|---|---|
| `stacked` | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | `gsm8k:16,mbpp:8,tinygsm:0.125` |
| `parent-gsm24` | `gsm8k:24,mbpp:16,tinygsm:2,metamathqa:0.513` | `gsm8k:16,mbpp:8,tinygsm:0.125` |

At tail 25, predict **Arithmetic +5 to +12 pp** from earlier tool initiation on nonnegative items. Predict **GSM8K Easy −1 to +2 pp** from more native tool traces and fewer alternative solution styles, **Python Math −1 to +1 pp** with its nominal training dose held fixed, and **MBPP Easy −1 to +1 pp** with the same MBPP catalog and tail. These ranges imply roughly **+0.5 to +4 pp overall** at equal subset weight. A material negative-subtraction gain is outside the hypothesis. Repeated GSM8K data may also encourage multi-call scripts or narrow GSM8K reasoning.

Parent-only kill criterion across the six paired seeds is a mean gain of at least **20 Arithmetic items with an accepted return** and **10 correct items**, both out of 200. Parents receive the full official evaluator with diagnostic collection during the same generation. The gate requires both thresholds before tail training. At tail 25, treat an overall gain as an adoption candidate only if both three-seed trios move positively overall and each of the three six-seed non-Arithmetic subset means stays within 1 pp of control or improves. Inspect Arithmetic call rate, correct-with-return, multi-call rate and seed SD. Report paired subset-stratified item and paired seed intervals for seeds 1, 2, 42 and separately for seeds 3, 4, 5. Tail 50, 75 and 100 are secondary, with validation-selected recipe peaks reported separately.

## Flags and strict ledger

Each phase uses one array task per seed, with the two arms executed on the same L40S allocation in that task. Seed order is `1,2,42,3,4,5`. Both phases use the W27 deterministic adapter with one rank, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, strict deterministic algorithms, math SDPA and FA3 disabled. The frozen SFT trainer, official tokenizer and official solver/evaluator are shared between arms. Both train stages start fresh optimizer state via `--load-optimizer 0`, set `--val-every -1 --run dummy` and use the stock warmdown ratio 0.5. The exact commands and seed-specific tags are in [run.sh](run.sh).

- Parent uses `--source base --model-tag d14 --model-step 4737 --max-seq-len 256 --device-batch-size 24 --batch-size 384 --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --save-every -1` and the arm's mixture.
- Tail uses `--source sft --model-step 1416 --max-seq-len 192 --device-batch-size 32 --batch-size 512 --num-iterations 150 --stop-after 100 --save-every 25 --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02` and the shared tail mixture.

The W2 checkpoint has 2,483,552,256 trained positions. Its model config yields **1,139,543,640 FLOPs/position** from `GPT.estimate_flops()`. Both SFT stages charge 98,304 positions per update, or **112,021,697,986,560 FLOPs/update**. These are integer ledger reconstructions for each seed of either arm. Catalog selection uses no model FLOPs. There is no RL stage.

| Endpoint | SFT updates charged | Exact lineage FLOPs |
|---|---:|---:|
| W2 base | 0 | 2,830,116,177,932,451,840 |
| Parent | 1,416 | 2,988,738,902,281,420,800 |
| Tail 25, primary | 1,441 | 2,991,539,444,731,084,800 |
| Tail 50 | 1,466 | 2,994,339,987,180,748,800 |
| Tail 75 | 1,491 | 2,997,140,529,630,412,800 |
| Tail 100 | 1,516 | 2,999,941,072,080,076,800 |

## Kuma CPU preflight

Kuma CPU preflight passed in `/scratch/bche/cs433-tooluse-design-sol-cf90f23`. The W2 weight SHA-256 is `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`, matching the published checkpoint. The preflight matched the base model and ledger to the frozen W2 reference and verified the catalog train/validation content digests, source manifests, W27 adapter and protected evaluator files. The full receipts are `ledger.json`, `inputs.sha256` and `loader.json`. The loader audit uses the stock tokenizer, seeded catalog mixture and frozen best-fit packing loop. It counts packed rows, supervised assistant positions and visible calculator start tokens before tensor creation. Packed rows use the same sequence length plus one target position as training, with counts limited to the consumed updates.

The full seed-42 parent replay consumed 569,463 of 897,145 available conversation slots in control and 579,890 of 897,172 in treatment. Control assistant-target counts match all four fields of the archived W34 seed-42 parent metadata exactly. The treatment raised visible calculator starts from **110,634 to 336,927**. Its GSM8K share of trained assistant targets rose from **4.45% to 13.75%**. The preflight also covers the first 25 parent updates for seeds 1, 2, 3, 4 and 5 and the complete 100-update seed-42 tail.

| Source | Control row share | Treatment row share | Control assistant targets | Treatment assistant targets | Control target share | Treatment target share |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 6.34% | 18.95% | 3,596,469 | 10,958,901 | 4.45% | 13.75% |
| MBPP | 0.79% | 0.80% | 406,385 | 417,750 | 0.50% | 0.52% |
| TinyGSM | 66.88% | 66.91% | 56,718,391 | 57,766,943 | 70.11% | 72.50% |
| MetaMathQA | 26.00% | 13.35% | 20,173,322 | 10,538,319 | 24.94% | 13.23% |

Across the five other seeds' first 25 parent updates, GSM8K supplied 4.17–4.58% of control targets and 13.17–13.70% of treatment targets. Paired calculator-start ratios ranged from 2.932× to 3.165×. The unchanged seed-42 tail through update 100 consumed 53,109 conversations and 106,844 visible calculator starts. Its assistant targets were 68.27% GSM8K, 29.80% TinyGSM and 1.93% MBPP.

## Submission and collection

Parent array `5252151` started on December 9 at 23:08:31 CET. Task 0 loaded W2 update 4,737, selected stacked seed 1 and advanced through update 117 on one L40S at the initial log check. Its rank receipt confirmed strict deterministic algorithms, math SDPA and FA3 disabled. The first three tasks completed their control evaluations and moved to the treatment mixture. The parent throttle was increased to six.

Kuma accepted tail array `5252632` on December 10, with three concurrent tasks allowed. Slurm showed `PENDING` with `Dependency=afterok:5252151_*(unfulfilled)` at the submission check. Allow up to 2 h 30 min per parent-pair task and 1 h 30 min per tail-pair task, subject to the L40S queue.

The dependent launcher is staged beside the original parent runner at `/scratch/bche/cs433-tooluse-design-sol-cf90f23/runner-dependent`. It verifies all 12 saved parent evaluations and writes its decision to `results/tail-gates/<array>_<task>/gate.json`. A missing evaluation, failed verification or failed threshold yields a reason in the receipt and exits the task successfully before training. The missing-evaluation smoke check ran the tail entry point on the login node, returned exit 0, wrote `gate.json` and left the tail training directory absent.

These are the submission and collection commands. The two arrays already have submission receipts.

```bash
ssh kuma 'bash /scratch/bche/cs433-tooluse-design-sol-cf90f23/runner/submit.sh parents'
ssh kuma 'bash /scratch/bche/cs433-tooluse-design-sol-cf90f23/runner-dependent/submit.sh tails'
ssh kuma 'bash /scratch/bche/cs433-tooluse-design-sol-cf90f23/runner-dependent/collect.sh'
```

The complete parent gate decision and tail scores are pending.
