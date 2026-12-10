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
