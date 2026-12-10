# W36 train and inference consistency on W2 d14

**Calculator outputs differed from their stored training text in 6,026 of 22,554 calls (26.72%).** Pure division differed in 98.01% of cases. Packing also let tokens from one conversation change the next conversation's logits on a frozen W2 checkpoint. The two tail experiments test byte-exact calculator row selection and conversation isolation separately, with the historical W2 parents held fixed.

**Conversation isolation scored 41.03% versus 39.88% for the same-array control at tail 75**, a three-seed paired difference of **+1.16 percentage points**. Both primary intervals span zero (item 95% CI [−0.26, +2.56], seed 95% CI [−4.26, +6.58]). The calculator-parity retry scored 39.35% at the same endpoint.

## Calculator parity

The census runs the official tokenizer's expression encode/decode through the engine's calculator and compares the exact returned text with `python_output`. The unchanged official solver, MeteredLM, and batched engine also replayed all 10,772 distinct SFT expressions and 10,770 distinct RL catalog expressions using a scripted CPU policy that emits the calls. Equal expressions use the same deterministic tool path, and each occurrence is compared with its own stored output. The audit verified the actual forced token sequence and its markers. The SFT renderer encodes the stored output as a separate part and masks it and both output markers from the loss. For output IDs inside the training row, mismatches change the context for later supervised tokens. The sampled expression and its Python markers are supervised.

| Built split | Rows | Tool rows | Calls | Formatting only | Numeric difference | Tool returned no output | Mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K SFT train | 7,100 | 7,009 | 22,554 | 5,991 | 35 | 0 | 26.72% |
| GSM8K SFT held-out | 373 | 369 | 1,162 | 316 | 6 | 0 | 27.71% |
| GSM8K fixed RL catalog train | 7,098 | 7,006 | 22,495 | 5,996 | 40 | 0 | 26.83% |
| GSM8K fixed RL catalog held-out | 373 | 370 | 1,217 | 307 | 1 | 0 | 25.31% |

The other built SFT sources checked were MBPP (446/23 train/held-out rows), TinyGSM (300,000/500), MetaMathQA (233,209/500), and Magicoder Broad (613/32). They contained zero structured calls. The fixed RL TinyGSM (50,000/500) and MBPP (420/22) sources also contained zero. The GSM8K formatter is the sole catalog code path that emits structured `python_output` parts.

| Operation set in SFT train | Calls | Mismatches | Mismatch rate | Calls after whole-row selection |
|---|---:|---:|---:|---:|
| Multiply | 8,191 | 1,384 | 16.90% | 3,815 |
| Add | 5,536 | 189 | 3.41% | 2,866 |
| Subtract | 3,906 | 115 | 2.94% | 1,623 |
| Divide | 3,321 | 3,255 | 98.01% | 8 |
| Divide + multiply | 1,046 | 1,035 | 98.95% | 2 |
| Other, including literals and unary expressions | 338 | 2 | 0.59% | 230 |
| Add + multiply | 101 | 2 | 1.98% | 52 |
| Add + subtract | 44 | 0 | 0.00% | 30 |
| Multiply + subtract | 27 | 2 | 7.41% | 12 |
| Add + divide | 23 | 23 | 100.00% | 0 |
| Divide + subtract | 10 | 10 | 100.00% | 0 |
| Add + divide + multiply | 6 | 6 | 100.00% | 0 |
| Divide + multiply + subtract | 3 | 3 | 100.00% | 0 |
| Floor divide | 2 | 0 | 0.00% | 1 |

Most differences are numerically equal after decimal parsing, such as stored `6` versus injected `6.0` for `12/2`. Numeric differences include the stored `1.8` versus `1.7999999999999972` for `80-78.2`. The training census found 9/36 mismatches for magnitudes of at least one million, 2/7 for negatives, and 5,044/18,857 for output blocks that fit entirely in the renderer's first 193 IDs. Solver replays covered a large integer, negative fractional output, a repeating decimal, comma handling, an empty expression, division by zero, and a rejected power expression. The real 3-second alarm was exercised with an injected slow evaluator. The solver received no forced output in that check. The catalog calls returned without observed failures.

The fixed RL catalog stores worked answers, but the policy rollout takes the user prompt and produces its own response through the engine. The reward uses the reference answer. Policy-gradient rows consume the engine's actual output and mask the inserted block via the fixed RL loss-mask logic. The catalog mismatches above therefore describe the references. Pretraining uses BOS-delimited plain-text documents with dense next-token supervision and cross-document packing. It supplies language and code training under a different objective from chat and has no structured calculator-output labels. W36 makes no changes to these stages.

## SFT packing and conversation boundaries

The packed loader keeps shifted assistant targets and pads with masked BOS tokens. The control still lets a conversation's token queries attend to earlier packed conversations. In addition, the embedding smear mixes the preceding token into the next BOS. The training-only adapter gates both paths, resets rotary positions to zero at every conversation BOS, and passes a block-diagonal causal mask to SDPA. The loader, supervised targets, positions per update, checkpoint state layout, and official evaluator follow the existing tail runner. Padding BOS tokens each form a singleton segment with no supervised targets.

| CPU float32 probe on frozen seed 1, tail 75 | Maximum absolute difference in second-chat logits |
|---|---:|
| Change only the first conversation, default full attention | 17.99277 |
| Change only the first conversation, isolated attention | 0 |
| Isolated second conversation in a packed row versus standalone full forward | 0.00002146 |

On one L40S without FA3, compiled bf16 forward/backward took a median of **52.50 ms** for the control and **54.70 ms** with isolation, a **4.18%** increase on a synthetic W2-shaped 32 × 192 microbatch over ten timed iterations after warm-up. Changing a preceding conversation again produced zero logit change with isolation, compared with a maximum of 17.97 without it. The isolated packed and standalone runs differed by at most 0.11453 logits in bf16. Each arm charges 112,021,697,986,560 FLOPs per update by the official analytic formula.

## Evaluation context coverage

Archived official tail-75 predictions for seeds 1, 2, and 42 record prompt plus decode steps per item, including any forced calculator output and the terminal step when present. Prompt lengths were recomputed through the official chat renderer. Cells are correct / total generations, with percentage accuracy in parentheses. Counts pool seed-item observations and are descriptive.

| Subset | Maximum prompt / total | Total >192 | ≤192 | 193–256 | 257–384 | >384 |
|---|---:|---:|---:|---:|---:|---:|
| Arithmetic | 16 / 526 | 6/600 (1.0%) | 331/594 (55.7%) | 0/1 (0%) | — | 0/5 (0%) |
| GSM8K Easy | 136 / 588 | 82/441 (18.6%) | 151/359 (42.1%) | 3/57 (5.3%) | 0/14 (0%) | 0/11 (0%) |
| Python Math | 80 / 572 | 163/600 (27.2%) | 303/437 (69.3%) | 75/155 (48.4%) | 0/2 (0%) | 0/6 (0%) |
| MBPP Easy | 290 / 802 | 38/273 (13.9%) | 13/235 (5.5%) | 1/19 (5.3%) | 0/3 (0%) | 0/16 (0%) |

One MBPP prompt already exceeds 192 IDs in all three seeds. Length is measured after generation and tracks both problem difficulty and model behavior. [W20's longer tail](../sft-tail-interventions/RESULTS.md) scored 2.29 pp below its matched control at tail 75. [W28's longer parent](../sft-parent-d14/RESULTS.md) improved on its contemporaneous control with a wide paired seed interval and led the archived recipe by 0.68 pp. W36 leaves sequence length at 192 so the two interventions have independent contrasts.

## Decode parity

The frozen seed-1 tail-75 checkpoint is probed on the shortest and longest released validation prompts in each subset. The two cached modes use the actual engine's single-prompt and ragged paths. Varied decode limits make the ragged cache process inactive rows alongside active rows. Same-prefix logits are compared with the uncached full forward with and without right padding. Independent greedy traces use the same engine token and calculator handling. A separate high-precision float32 diagnostic with TF32 disabled tests whether divergences shrink when precision changes. Eight prompts and up to 32 new tokens per prompt define the probe's scope.

| Same-prefix decode comparison | bf16 maximum absolute logit error | bf16 argmax flips / 176 | float32 maximum absolute error | float32 flips / 176 |
|---|---:|---:|---:|---:|
| Ragged KV cache vs unpadded full forward | 0.55850 | 0 | 0.00002766 | 0 |
| Single-prompt KV cache vs unpadded full forward | 0.43425 | 1 | 0.00002575 | 0 |
| Right-padded full forward vs unpadded full forward | 0.47363 | 1 | 0.00002956 | 0 |
| Ragged KV cache vs right-padded full forward | 0.47363 | 1 | 0.00003624 | 0 |

The eight prefills matched exactly. The official ragged batch matched every unpadded greedy completion in bf16. The single-prompt cache and padded full forward first differed from the unpadded forward at zero-based generated offsets 14 and 12 respectively on GSM8K Easy item `41`. The single-cache flip had a full-forward top-two margin of 0.01458 logits. All generated tokens agreed in float32. The change with precision, together with the padded-vs-unpadded full-forward difference, implicates numerical sensitivity to kernel shape on L40S. The observations did not reveal a systematic cache-position or padding error. The fixed solver uses the default precision and batching.

## Experiment design and compute

The W20 tail trainer and evaluator are reused. Parent weights, model geometry, training data manifests, the tokenizer, and the trainer and evaluator sources are checked by SHA-256. Frozen parents are the W2 three-seed 1,416-update artifacts used by W28's reference recipe. The control and both arms share the seed-specific parent, fresh optimizer, LR fraction 0.4, 150-step schedule, 100-update stop, and official checkpoints at 50, 75, and 100. The primary comparison is each arm against its same-array control at 75 across seeds 1, 2, and 42. The collection verifies per-checkpoint lineage and evaluation, and uses W20's 20,000 stratified paired item bootstrap and paired seed t interval. Selected peaks are reported separately.

| Arm | Change | Basis for the contrast |
|---|---|---|
| `c` | W20 control rerun | Measures current-array baseline with W2 parents. |
| `parity` | Select the 3,055/7,100 frozen GSM8K training conversations whose complete calculator traces agree byte for byte, including 91 rows without a tool call. The train view preserves original row order and bytes before the usual seeded shuffle. | Removes unconditional training access to incompatible output strings. It also reduces GSM8K exposure and retains only 10 of 4,409 calls whose expression includes true division. This contrast measures the selection as a whole. |
| `boundary` | Mask cross-conversation attention and smear and reset rotary positions at BOS | Eliminates a dependency unavailable to the official single-conversation solver. |

At 98,304 positions per update, cumulative training FLOPs at tail 50, 75, and 100 are respectively 2,994,339,987,180,748,800, 2,997,140,529,630,412,800, and 2,999,941,072,080,076,800. GPU probes are forward/backward measurements on frozen weights without optimizer updates.

## Paired official validation

The six completed control and boundary tasks scored all 638 validation items at each checkpoint. The collection verified their parent lineage and strict FLOP cap. Deltas use unrounded scores. Item intervals resample validation items within each subset and retain pairing across arms and seeds. Seed intervals use the three paired SFT-seed differences.

| Tail update | Control mean | Boundary mean | Boundary − control (pp) | Item 95% CI (pp) | Seed 95% CI (pp) |
|---|---:|---:|---:|---:|---:|
| 50 | 37.70% | 39.86% | +2.16 | [+0.85, +3.45] | [−1.00, +5.31] |
| **75, primary** | **39.88%** | **41.03%** | **+1.16** | **[−0.26, +2.56]** | **[−4.26, +6.58]** |
| 100 | 37.36% | 39.85% | +2.48 | [+1.07, +3.88] | [−5.81, +10.77] |

| Tail 75 | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---:|---:|---:|---:|---:|
| Control | 39.88% | 55.33% | 35.37% | 63.67% | 5.13% |
| Boundary | 41.03% | 56.83% | 37.87% | 64.67% | 4.76% |
| Difference (pp) | +1.16 | +1.50 | +2.49 | +1.00 | −0.37 |

| SFT seed at tail 75 | Control | Boundary | Difference (pp) |
|---|---:|---:|---:|
| 1 | 40.13% | 40.57% | +0.44 |
| 2 | 38.48% | 42.08% | +3.61 |
| 42 | 41.02% | 40.44% | −0.58 |

The boundary means are higher at all three measured updates, with the largest tail-75 gain in seed 2. Both arms reach their highest three-seed mean at tail 75. Across the sampled checkpoints, the control's best individual result is seed 42 at tail 75 (41.02%), and the boundary arm's is seed 2 at tail 100 (42.31%).

## Jobs and collection

- Kuma scratch root is `/scratch/bche/cs433-train-infer-consistency-5c6511b`.
- GPU speed probe `5240607` completed on `kl006` with exit `0:0`. Array `5240608` finished the six control and boundary tasks with exit `0:0`. Parity tasks `1`, `4`, and `7` exited before the first update because the GSM8K wrapper returned only the selected training task. The W20 loader expects the pair of training and held-out tasks.
- Retry array `5240853` contains only tasks `1`, `4`, and `7` for seeds 1, 2, and 42. The fix returns the selected train split and the original held-out split. A CPU run through the W20 mixture builder verified all 89,948 mixture rows and the same audited selection digest. All three GPU tasks produced identical selection receipts, saved update-25 checkpoints, and logged through at least update 31. Parity comparisons will pair seeds and items with the original control tasks in `5240608`, across the two Slurm arrays.
- Diagnostic job `5240568` failed in single-row trace indexing. The corrected job `5240584` produced both decode receipts, then failed compiling the boundary benchmark because the adapted forward exposed globals outside the model module. The adapter now exposes its globals in the in-memory model module for Dynamo. The scheduler cancelled both prior dependent arrays `5240569` and `5240585` before training.
- CPU evidence is in scratch `audit.json`, `replay-all.json`, `rl-audit.json`, `rl-replay-all.json`, `cpu-boundary.json`, and `preflight.json`. A copy of the SFT census and context coverage is in [audit-receipt.json](audit-receipt.json).

For a fresh scratch root, stage this directory as `runner/`, then run `bash runner/audit.sh`, `bash runner/prepare.sh`, and `bash runner/submit.sh` in order. The corrected memory-only adapter also passed a CPU compiled forward/backward with all model parameter gradients present.

Collect and render current status or final results from any host with the Kuma alias.

```bash
ssh kuma 'bash /scratch/bche/cs433-train-infer-consistency-5c6511b/runner/collect.sh'
```

## W36c parent and tail isolation

W36c compares the archived recipe with isolation applied in both SFT stages. Both arms start from the frozen W2 d14 base at update 4,737, use SFT seeds 1, 2, and 42, and keep the same recipe schedule, packing geometry, and data sources. The 1,416-update parent uses the 2,220-update LR horizon, initial LR fraction 0.8, and mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The 100-update tail uses the 150-update horizon, initial LR fraction 0.4, and mixture `gsm8k:16,mbpp:8,tinygsm:0.125`. The W28 runner checks the base-to-parent and parent-to-tail ledgers and evaluates the unchanged official suite at tail 50, 75, and 100. Tail 75 is the primary endpoint.

| Arm | Parent | Tail |
|---|---|---|
| Control | Default packing | Default packing |
| Boundary | Isolated conversations | Isolated conversations |

The parity-only W36 retry did not qualify for a combined arm. The deployed submit-time gate required all prior jobs to have finished. The three primary receipts were independently checked by timestamp and score and show **39.35% for parity-only versus 39.88% for its original control** (−0.52 pp, item 95% CI [−2.62, +1.55], seed 95% CI [−12.87, +11.82]). The source runner now gates on the primary receipts directly.

The preflight verified the W2 base, tokenizer, catalog manifests and data, and the code reused from W28 and W36 by SHA-256. Each arm retains 98,304 positions and 112,021,697,986,560 analytic FLOPs per update. Projected lineage reaches 2,997,140,529,630,412,800 FLOPs at tail 75 and 2,999,941,072,080,076,800 at tail 100, within the strict cap of 3e18. The runner verifies the actual checkpoints before official evaluation.

Kuma array `5240920` is in `/scratch/bche/cs433-w36c-parent-boundary-1deecac`. Tasks 0/1 are control/boundary for seed 1, 2/3 for seed 2, and 4/5 for seed 42. The array throttle was raised from four to six so all six jobs could start without waiting for another lineage to finish. All six tasks logged parent optimizer updates, with latest observed updates of 129, 124, 128, 127, 113, and 14, respectively. The scratch directory contains `preflight.json`, `gate.json`, `gate-primary-receipts.json`, and the Slurm logs. Official scores and checkpoint ledger verification are pending.

```bash
ssh kuma 'bash /scratch/bche/cs433-w36c-parent-boundary-1deecac/runner/collect.sh'
```
