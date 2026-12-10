# W52 split2-t50-r01 submission: how it was made (50.56%)

**Score: 50.56% on the 638-item validation suite. FLOPs: 2,999,941,072,080,076,800 (strict cap 3e18). No RL.** The submitted policy uniformly averages two independently trained two-stage SFT branches built on top of one shared W2 d14 pretrained base (`w2`, step 4,737). Each branch runs a 708-update `stack512` parent on a 1,110-update horizon followed by a 50-update tail on a 150-update horizon, then [`runs/weight-averaging/export_split2.py`](../weight-averaging/export_split2.py) blends the two `tail/model_000050.pt` weights 50/50 in FP64. [`runs/experiment-split2-t50.sh`](../experiment-split2-t50.sh) rebuilds the full pipeline from scratch.

## How it was made

### Step 1: Pretraining (2.830e18 FLOPs, 94.34% of the budget)

- **Model.** d14: 14 layers, width 896, 7 heads, context 1,024, sliding-window pattern `L`, vocab 32,768.
- **Data.** Catalog sources built by `scripts.prepare_data --config configs/data/fullbudget-pretrain.json`:
  - FineWeb, 4 shards (also trains the fixed tokenizer);
  - FineMath-4+, 10 shards;
  - CodeParrot-clean, 8 shards.
- **Mixture.** `fineweb:0.2, finemath_fullbudget:0.4, codeparrot_fullbudget:0.4`.
- **Schedule.** 4,737 updates of 512 × 1,024 tokens, matrix LR 0.02 (Muon), warmdown ratio 0.25, random initialization (`w2` base).

### Step 2: Two independent SFT parents (2 × 708 updates, 2 × 7.931e16 FLOPs)

- **Starting point.** Both branches start from the same step-4,737 W2 base with fresh optimizers and strict CUDA determinism.
- **Seeds.** Branch 1 parent seed `52131`; branch 2 parent seed `52132`.
- **Mixture.** `gsm8k:8, mbpp:16, tinygsm:2, metamathqa:1` (`tinygsm` capped at 300,000 rows).
- **Row treatment ("stack512").** Selects conversations that fit completely within 512 positions ([`runs/submission-best/train_parent.py`](../submission-best/train_parent.py)) and masks attention at conversation boundaries ([`runs/sft-redesign/boundaries.py`](../sft-redesign/boundaries.py)).
- **Schedule.** 512 positions, batch 192, microbatch 12, initial LR fraction 0.8, warmdown ratio 0.5, 708 updates on a 1,110-update cosine/linear LR horizon (`round(1,149 × 708 / 733) = 1,110`, scaled from W41b's 733/1,149 parent schedule).

### Step 3: Two independent SFT tails (2 × 50 updates, 2 × 5.601e15 FLOPs)

- **Starting point.** Each branch resumes from its own step-708 parent with a **fresh optimizer**.
- **Seeds.** Branch 1 tail seed `52133`; branch 2 tail seed `52134`.
- **Mixture.** `gsm8k:16, mbpp:8, tinygsm:0.125`.
- **Schedule.** 192 positions, batch 512, microbatch 32, standard packing, initial LR fraction 0.4, warmdown ratio 0.5, embedding LR 0.3, unembedding LR 0.008, matrix LR 0.02, 50 updates on a 150-update horizon. Extending tail length from W41b's 25 updates to 50 updates uses the exact compute freed by shortening each parent from 733 to 708 updates (`2 × (733 + 25) = 2 × (708 + 50) = 1,516` total SFT updates).

### Step 4: Uniform 50/50 weight soup (0 extra training FLOPs)

- [`runs/weight-averaging/export_split2.py`](../weight-averaging/export_split2.py) averages `tail1/model_000050.pt` and `tail2/model_000050.pt` using FP64 accumulation before casting each tensor back to its original `bfloat16` dtype, and takes the UID union of the two branch ledgers so the shared W2 base is counted once and all four SFT stages are counted in full.

## Observed spread and ongoing confirmation

The W52 `split2-t50` recipe has **two completed soups so far**: `split2-t50-r01` (`50.56%`) and `split2-t50-r02` (`49.81%`), averaging **50.19% ± 0.53 pp** (`+2.43 pp` vs. W41b `split2`'s `47.76% ± 0.97 pp`). A **six-soup confirmation** is running in **W52b** (three W52 `split2-t50` confirmatory replicates plus three `s123` `split2-t50` replicates alongside tail-75 comparisons; see [`runs/weight-averaging/w52/w52b/RESULTS.md`](../weight-averaging/w52/w52b/RESULTS.md)). Full from-scratch GPU rebuild spread and hidden test-suite performance remain unmeasured.

## Ledger

| Count | Stage | Updates per stage | FLOPs per stage | Total FLOPs |
|---:|---|---:|---:|---:|
| 1 | Shared W2 pretraining (`d14`, step 4,737) | 4,737 | 2,830,116,177,932,451,840 | 2,830,116,177,932,451,840 |
| 2 | Independent `stack512` SFT parents (`52131`, `52132`) | 708 | 79,311,362,174,484,480 | 158,622,724,348,968,960 |
| 2 | Independent 192-pos SFT tails (`52133`, `52134`) | 50 | 5,601,084,899,328,000 | 11,202,169,798,656,000 |
| **5** | **Total** | | | **2,999,941,072,080,076,800** |

---

## Verification record

The packaged submission lives at `/scratch/bche/results/submission/w52-split2-t50-r01/` on Kuma and reproduces **50.5632%** (`50.56`) on all 638 validation items under the strict `3e18` FLOP budget (`data_flops = 0.0`).

| Artifact | Kuma location | SHA-256 |
|---|---|---|
| Packaged policy | `/scratch/bche/results/submission/w52-split2-t50-r01/policy/model_000000.pt` | `d20f404247b7d8b8433f48ea65a2f0d2b7c91948f2a9cebefad4be94b9e63e7b` |
| Original W52 averaged checkpoint | `/scratch/bche/results/checkpoints/sft/weight-averaging-w52/split2-t50-r01/model_000000.pt` | `d20f404247b7d8b8433f48ea65a2f0d2b7c91948f2a9cebefad4be94b9e63e7b` |
| Shared W2 base | `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14/model_004737.pt` | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` |
| Parent 1 (`seed 52131`, step 708) | `/scratch/bche/cs433-weight-averaging-0d48585-w52/runs/split2-t50-r01/nanochat/chatsft_checkpoints/parent1/model_000708.pt` | `b0498e72d0e3f36fce2d8f90ff73bff54b5630e1c5451df2278955fda30e57b1` |
| Tail 1 (`seed 52133`, step 50) | `/scratch/bche/cs433-weight-averaging-0d48585-w52/runs/split2-t50-r01/nanochat/chatsft_checkpoints/tail1/model_000050.pt` | `364249d757c4bf8d488931b2bfdb5edbeb2e86744b200f72922be80b71b84262` |
| Parent 2 (`seed 52132`, step 708) | `/scratch/bche/cs433-weight-averaging-0d48585-w52/runs/split2-t50-r01/nanochat/chatsft_checkpoints/parent2/model_000708.pt` | `45a4b9d6dd147d2d0b8ad5d05437957144601729768edafcf966206446a86823` |
| Tail 2 (`seed 52134`, step 50) | `/scratch/bche/cs433-weight-averaging-0d48585-w52/runs/split2-t50-r01/nanochat/chatsft_checkpoints/tail2/model_000050.pt` | `628159dc19a3774ded894d01deef57a263dd6cc9fec08bcdea4528fc2bb3d810` |
| Packaged tokenizer | `policy/tokenizer/tokenizer.pkl` | `38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459` |
| Packaged token byte counts | `policy/tokenizer/token_bytes.pt` | `39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996` |

1. **Ledger union & FP64 export replay** ([`verify-ledger.log`](verify-ledger.log), [`export-check.log`](export-check.log)): verified that the archived soup's `meta_000000.json` stages equal the exact UID union of `tail1/meta_000050.json` and `tail2/meta_000050.json` (`5` unique stages, `2,999,941,072,080,076,800` FLOPs), and re-running [`runs/weight-averaging/export_split2.py`](../weight-averaging/export_split2.py) on the two tail-50 checkpoints reproduced `model_000000.pt` byte for byte (`d20f404247b7d8b8433f48ea65a2f0d2b7c91948f2a9cebefad4be94b9e63e7b`).
2. **Submission packaging** ([`make_submission.log`](make_submission.log), [`submission.json`](submission.json), [`data_card.json`](data_card.json), [`data_manifest.json`](data_manifest.json), [`ingredients.json`](ingredients.json)): `python -m scripts.make_submission` accepted the five-stage ledger (`3.000e+18` FLOPs), matched all 7 catalog source manifests with zero warnings, and printed `status: OK, within budget`.
3. **FLOP estimator check** ([`check_flops.log`](check_flops.log)): `python -m scripts.check_flops --depth 14 --max-seq-len 256 --window-pattern L` passed with relative errors of `0.00%` (train), `-1.87%` (prefill), and `0.00%` (decode).
4. **Packaged validation evaluation** ([`evaluate.log`](evaluate.log), [`evaluation.json`](evaluation.json)): Kuma job `5269692` (`COMPLETED`, exit `0:0`, elapsed `00:00:41` on `kl005`) evaluated `/scratch/bche/results/submission/w52-split2-t50-r01/policy` in `33s` and matched the historical [W52 r01 evaluation](split2-t50-r01.json):

| Validation subset | Accuracy |
|---|---:|
| Arithmetic (`math/arithmetic`, `n=200`) | 85.50% |
| GSM8K Easy (`math/gsm8k_easy`, `n=147`) | 42.86% |
| Python Math (`code/python_math`, `n=200`) | 69.50% |
| MBPP Easy (`code/mbpp_easy`, `n=91`) | 4.40% |
| **Final score (`n=638`)** | **50.56%** |

```text
              code/mbpp_easy:   4.40%  (n=91)
            code/python_math:  69.50%  (n=200)
             math/arithmetic:  85.50%  (n=200)
             math/gsm8k_easy:  42.86%  (n=147)
                 family code:  36.95%
                 family math:  64.18%
                 FINAL SCORE:  50.56
--------------------------------------------------------------------------------
      inference tokens: mean 129 / max 573 per problem (allowance 16,384; inference FLOPs, not charged: 4.29e+10 per problem)
            C_pretrain: 2.830e+18 FLOPs ( 94.34% of budget)
                 C_SFT: 1.698e+17 FLOPs (  5.66% of budget)
                  C_RL: 0.000e+00 FLOPs (  0.00% of budget)
               C_total: 3.000e+18 FLOPs (100.00% of budget B=3.0e+18)
                status: OK, within budget
     C_data (not in B): 0.000e+00 FLOPs declared for data selection
Evaluation time: 33s
Wrote /scratch/bche/results/submission/w52-split2-t50-r01/evaluation.json
```

## From-scratch rebuild

Run [`runs/experiment-split2-t50.sh`](../experiment-split2-t50.sh) from the repository root with four GPUs and a fresh `NANOCHAT_BASE_DIR`:

```bash
NPROC=4 NANOCHAT_BASE_DIR="$(mktemp -d)" SUBMISSION_DIR=submission-split2-t50 bash runs/experiment-split2-t50.sh
```
