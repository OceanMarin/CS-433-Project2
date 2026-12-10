# Best single checkpoint: how it was made (48.60%)

**Score: 48.60% on the 638-item validation suite. FLOPs: 2.999941e18 (strict cap 3e18). No RL.** The model was built in three training steps, followed by checkpoint selection. [`runs/experiment.sh`](../experiment.sh) runs them in this order.

## Step 1: Pretraining (2.830e18 FLOPs, 94.3% of the budget)

- **Model.** d14: 14 layers, width 896, context 1,024, sliding-window pattern `L`. This is the nanochat architecture, unchanged.
- **Data.** Catalog sources built by `scripts.prepare_data --config configs/data/fullbudget-pretrain.json`:
  - FineWeb, 4 shards;
  - FineMath, 10 shards;
  - CodeParrot, 8 shards.
  - These are plain catalog shards: no filtering and no model-based selection.
- **Mixture.** `fineweb:0.2, finemath_fullbudget:0.4, codeparrot_fullbudget:0.4`.
- **Schedule.**
  - 4,737 updates of 512 × 1,024 tokens.
  - Muon matrix LR 0.02; AdamW for embeddings and the head (nanochat defaults).
  - The last 25% of updates are warmdown.
  - Initialization seed 123.

## Step 2: SFT parent (1,416 updates, 1.586e17 FLOPs)

- **Starting point.** The step-1 base, with a fresh optimizer.
- **Mixture.** `gsm8k:8, mbpp:16, tinygsm:2, metamathqa:1`.
  - GSM8K rows contain calculator tool calls.
  - TinyGSM is capped at 300k rows.
- **"stack512-short" row treatment.** The handout's SFT cuts rows at a short context. Our parent changes this in two ways:
  - it keeps only conversations that fit **completely** in 512 positions, so no answer is cut off ([`train_parent.py`](train_parent.py));
  - it packs several of these whole conversations per sequence, but masks attention at conversation boundaries, so a conversation cannot attend to the previous one ([`runs/sft-redesign/boundaries.py`](../sft-redesign/boundaries.py)).
  - Both are training-time data and masking changes only. The model and the inference engine are unchanged.
- **Schedule.**
  - 512 positions, batch 192.
  - Initial LR fraction 0.8.
  - The 1,416-update LR horizon is run to the end ("short", as opposed to the 2,220-update horizon of plain stack512).
  - Seed 42.

## Step 3: SFT tail (100 updates, 1.120e16 FLOPs)

- **Starting point.** The parent, with a **fresh optimizer**.
- **Mixture.** `gsm8k:16, mbpp:8, tinygsm:0.125`. This leans heavily on GSM8K rows with calculator calls.
- **Schedule.**
  - 192 positions, batch 512.
  - Initial LR fraction 0.4, warmdown ratio 0.5, 150-update horizon, stopped at update 100.
  - Embedding LR 0.3, unembedding LR 0.008, matrix LR 0.02.
- **Why the tail matters.** The parent almost never calls the calculator: it scores about 10% on Arithmetic. The tail installs the tool-call habit, and this checkpoint reaches 79.5% on Arithmetic.

## Step 4: Checkpoint selection

Tail checkpoints were saved at updates 25, 50, 75 and 100. Across seeds, recipes and bases, we picked the checkpoint with the highest official validation score. The rules allow selection on the validation suite.

## Read this before quoting the number

- **48.60% is the best of many validation-evaluated checkpoints, so it includes seed luck.**
  - The same recipe on the same base averages 45.40% at tail 100 over three seeds: 48.60, 44.38 and 43.22.
  - Seed SD is about 3 pp.
  - A from-scratch rerun on different GPUs (A100 instead of L40S) should be expected near 45%, not 48.6%.
- **A more stable alternative:** the split2 soup averages 47.76% with an SD of 0.97 pp across seeds. See [its brief](../weight-averaging/w41b/BRIEF.md).

## Ledger

| Stage | Updates | FLOPs |
|---|---:|---:|
| Pretraining | 4,737 | 2,830,116,177,932,451,840 |
| SFT parent | 1,416 | 158,622,724,348,968,960 |
| SFT tail | 100 | 11,202,169,798,656,000 |
| **Total** | | **2,999,941,072,080,076,800** |

The section below is the package verification record.

---

# W38 stack512-short submission

The packaged policy is the catalog's `d14-check/d14-20-40-40-s123/w38-stack512-short-s42-t100`. The official packaged dry-run reproduced **48.5981%** on all 638 validation problems. The ledger records **2.999941072080077e18** FLOPs, within the strict 3e18 limit.

| Artifact | Kuma location | SHA-256 |
|---|---|---|
| Packaged policy | `/scratch/bche/results/submission/w38-stack512-short-s123-s42-t100/policy/model_000100.pt` | `efc58a61446bab9ae5d5f4cb5cfc4866c0730c30b38665ac8b1c8a5b6b5a832b` |
| Original selected checkpoint | `/scratch/bche/results/checkpoints/sft/d14-check/d14-20-40-40-s123/w38-stack512-short-s42-t100/model_000100.pt` | `efc58a61446bab9ae5d5f4cb5cfc4866c0730c30b38665ac8b1c8a5b6b5a832b` |
| Pretraining checkpoint | `/scratch/bche/results/checkpoints/pretraining/d14-check/d14-20-40-40-s123/base/model_004737.pt` | `42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d` |
| SFT parent | `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs/s123-stack512-short-s42/nanochat/chatsft_checkpoints/parent/model_001416.pt` | `e79ad329bba2cfcf1c8bea91dcfa9bf367532d24ea3a084c831be9c519160377` |
| Packaged tokenizer | `policy/tokenizer/tokenizer.pkl` under the package directory | `38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459` |
| Packaged token byte counts | `policy/tokenizer/token_bytes.pt` under the package directory | `39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996` |

`make_submission` reported `status: OK, within budget`, with seven matching manifest fingerprints, seven completed data-card source descriptions, and zero data warnings. `check_flops --depth 14 --max-seq-len 256 --window-pattern L` passed, with relative errors of 0.00% for training, −1.87% for prefill, and 0.00% for decode.

| Validation subset | Correct / total | Accuracy |
|---|---:|---:|
| Arithmetic | 159 / 200 | 79.50% |
| GSM8K Easy | 61 / 147 | 41.50% |
| Python Math | 138 / 200 | 69.00% |
| MBPP Easy | 4 / 91 | 4.40% |

The [packaged evaluation](evaluation.json) matched the original [W38 evaluation](historical-validation.json) across the official configuration, subset and family summary, inference accounting and FLOP ledger. Kuma job `5263945` completed in 1m 12s on one L40S. The evaluator took 61s and ended with:

```text
                 FINAL SCORE:  48.60
               C_total: 3.000e+18 FLOPs (100.00% of budget B=3.0e+18)
                status: OK, within budget
```

The one-GPU smoke test is Kuma job `5263930`. Its warm catalog-data cache matches all seven historical fingerprints. In the disposable deployment, LF line endings match the cached manifests' validation-suite signature. The evaluator reads the same JSONL records. The test rebuilds the fixed tokenizer and runs depth-4 pretraining for two updates, parent SFT for two updates, and tail SFT for three updates. It evaluates and packages tail step 3, then evaluates the packaged model on the same 16 validation problems.

The locked GPU environment installed successfully. The standard preparation command checked all seven sources, and the parent adapter reproduced the four archived index lists exactly using the original tokenizer. At 13:49 CET on December 10, Kuma reported the smoke job pending on priority and projected a 20:06 CET start. The end-to-end run and its wall time are pending.

The smoke receipt is `/scratch/bche/cs433-submission-w49-stack512/smoke-5263930.log`, and its packaged evaluation is `/scratch/bche/cs433-submission-w49-stack512/smoke-packaged.json`. Collect the runtime and evaluator tail with:

```bash
ssh kuma 'sacct -j 5263930 -n -X -o JobID,State,ExitCode,Elapsed,NodeList; tail -25 /scratch/bche/cs433-submission-w49-stack512/smoke-5263930.log'
```

See [the experiment notes](../experiment.NOTES.md) for the historical commands, recipe means and reproducibility limits.
