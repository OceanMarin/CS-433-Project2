# W59 split2-t50 SFT reproducibility

**The two reruns matched byte for byte on different L40S nodes and scored 52.4935%.** Both parents, both tails, the FP64 soup and all saved official predictions matched between reruns. Every learned stage differed from the archived W52 package, which scored **50.5632%**. This verifies repeatability of the current SFT runner conditional on the frozen W2 base. [Candidate package](../submission-split2-t50/README.md) · [Original W52 study](../weight-averaging/w52/RESULTS.md)

| Stage | Seed | Updates | Horizon | Reference SHA-256 |
|---|---:|---:|---:|---|
| W2 base | 42 | 4,737 | 4,737 | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` |
| Parent 1 | 52131 | 708 | 1,110 | `b0498e72d0e3f36fce2d8f90ff73bff54b5630e1c5451df2278955fda30e57b1` |
| Tail 1 | 52133 | 50 | 150 | `364249d757c4bf8d488931b2bfdb5edbeb2e86744b200f72922be80b71b84262` |
| Parent 2 | 52132 | 708 | 1,110 | `45a4b9d6dd147d2d0b8ad5d05437957144601729768edafcf966206446a86823` |
| Tail 2 | 52134 | 50 | 150 | `628159dc19a3774ded894d01deef57a263dd6cc9fec08bcdea4528fc2bb3d810` |
| Packaged soup | — | — | — | `d20f404247b7d8b8433f48ea65a2f0d2b7c91948f2a9cebefad4be94b9e63e7b` |

The study archives the runtime paths from repository commit `05d4dc291cedaf71302758138c5e4288662ea511` in a new scratch root. It extracts the candidate runner from its SFT environment exports to the end, preserving the SFT, averaging, direct evaluation and packaging commands and normalizing shell line endings to LF. It supplies the already installed locked GPU environment and read-only package-matched tokenizer, standard catalog builds and W2 base. This bypasses environment installation, data rebuild, tokenizer training and pretraining. The two Slurm jobs have separate writable caches, submissions, checkpoints and logs. Each then runs the official evaluator with `--submission` on its own new package.

The reference exact ledger is **2,999,941,072,080,076,800 FLOPs**. It counts W2 once at 2,830,116,177,932,451,840 FLOPs, plus two times 79,311,362,174,484,480 for parents and two times 5,601,084,899,328,000 for tails. No RL or data-selection compute is recorded. The reference official subset scores are Arithmetic **85.50%**, GSM8K Easy **42.86%**, Python Math **69.50%**, and MBPP Easy **4.40%**.

## Grader dry check

**The historical CRLF launch error is fixed in the repository.** The W59 snapshot at `05d4dc2` contained CRLF and Bash reported `set: pipefail\r: invalid option name` on line 3. The command trace used a disposable LF-normalized copy, and the package copy and archived candidate contained the same commands after line-ending normalization. Commit `28c1bb2` adds `.gitattributes` with `text eol=lf` for shell and Python files. Git reports LF in the candidate runner's index and working copy. The canonical entrypoint remains on the older recipe pending final selection.

The candidate runner assumes invocation from the repository root. Its dependencies are repository-relative except for configurable caches and output directories.

| Path or interface | What the grader needs |
|---|---|
| `runs/experiment.sh` | The committed canonical entrypoint selects the older seed-123 single-lineage submission. It must point to the split2-t50 runner if grading uses this path. The packaged `experiment.sh` is a copy of the candidate runner. |
| `pyproject.toml`, `uv.lock`, `.venv/bin/activate` or `$UV_PROJECT_ENVIRONMENT/bin/activate` | Bash, `uv`, a supported Python and access to the locked GPU wheels. The script runs `uv sync --locked --extra gpu` and activates the resulting environment. |
| `configs/data/fullbudget-pretrain.json`, `configs/mixtures/fullbudget-pretrain.json` | The script builds all seven catalog sources with `scripts.prepare_data`. Catalog availability and fingerprints need to match the archived build. |
| `scripts/tok_train.py`, `scripts/base_train.py` | The script trains the tokenizer and W2 locally. The source W2 run used four L40S ranks. `NPROC=4` is the default and presumes four available ranks during pretraining. |
| `runs/sft-redesign/{adapter,boundaries,parent_rows}.py`, `runs/submission-best/train_parent.py`, `scripts/chat_sft.py` | The runner sets the repo-root import path, restricts SFT to one GPU, rebuilds complete-row selection from the catalog, and runs strict deterministic SFT. |
| `$NANOCHAT_BASE_DIR` | Defaults to `$HOME/.cache/nanochat-w52-split2-t50`. The rebuild needs a fresh writable directory for data, tokenizer, base, SFT checkpoints, receipts and evaluation. The exporter expects the soup output directory to be absent. |
| `$NANOCHAT_BASE_DIR/base_checkpoints/w2`, `chatsft_checkpoints/`, `evaluation/` | The same script produces these paths. There is no named dependency on the archived Kuma checkpoints in the candidate runner. |
| `runs/weight-averaging/{export_split2,soup}.py`, `runs/submission-split2-t50/submission-card.json` | The exporter verifies the union ledger, and `scripts.make_submission` writes the policy plus lineage and runner. |
| `$SUBMISSION_DIR`, `data/val/{math_val,code_val}.jsonl` | Output defaults to `submission-split2-t50`. Direct official validation uses the bundled suite. The runner packages the model after direct evaluation. W59 explicitly exercises `--submission` as a separate verification step. |

The script does not pin the GPU driver, node, or the exact original pretraining runtime. Its strict SFT wrapper begins after the W2 pretraining command. The dry check traces environment installation, standard catalog preparation, tokenizer training, pretraining, all four SFT stages, averaging, evaluation and packaging without executing the mocked commands. It cannot establish bitwise reproduction of a fresh W2 base.

## Kuma and collection

Scratch root `/scratch/bche/cs433-repro-split2-t50-05d4dc2`. The collector verifies SHA-256, same-name tensor values and FP64 maximum absolute and relative L2 error against the archived checkpoints. It also identifies the first changed stage and the first differing logged loss within that stage, and compares the strict runtime receipts with W52.

| Independent rerun | Kuma job | GPU | Elapsed | State |
|---|---|---|---:|---|
| A | `5270765` | L40S on `kl003` | 45:48 | Completed, `0:0` |
| B | `5270767` | L40S on `kl019` | 45:49 | Completed, `0:0` |

Preflight verified the package checkpoint hashes, W2 and tokenizer checksums, all seven catalog manifest fingerprints and the exact compute ledger. Both rerun packages passed the same seven-source manifest check and carried the exact **2,999,941,072,080,076,800 FLOP** ledger with zero RL and data-selection compute.

## Checkpoint and official score comparison

The hashes below apply to both reruns. Each of the five weight files matches between A and B. Distances use all tensors in each checkpoint against the corresponding archived checkpoint, with FP64 accumulation and relative L2 defined as `‖rerun − archive‖₂ / ‖archive‖₂`. All 105 tensors differed from the archive at each learned stage.

| Stage | Shared rerun SHA-256 | Max absolute difference | Relative L2 | First differing logged loss update |
|---|---|---:|---:|---:|
| Parent 1 | `4cba30de90b220f9bf4d7d63e019ba6925c11400081b355d13d6fe4af7f13dd2` | 20.8125 | 0.29201805 | 2 |
| Tail 1 | `faaf3f37d38b68954074157054cfdf0ba3cf3832a3a6f8755b0cfeb98d6a3fc1` | 20.8750 | 0.29501933 | 1 |
| Parent 2 | `47057993f50954558e7d2fd552f500dd09f7cb964fff3bbd49bf0e4b7896e0d8` | 20.34375 | 0.27705354 | 3 |
| Tail 2 | `455b3b6926993aa6f462869e5126d084954748b5176f8a4fffa4f336dc1e086c` | 20.5000 | 0.28018983 | 1 |
| Packaged soup | `76b6c0d543090114a824473a2f3e85a8810d88480299d53972486e324e1a1fd6` | **15.4375** | **0.20974246** | — |

| Official `--submission` | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall |
|---|---:|---:|---:|---:|---:|
| Archived W52 r01 | 85.50% | 42.86% | 69.50% | 4.40% | 50.5632% |
| Rerun A | 88.50% | 45.58% | 71.50% | 4.40% | 52.4935% |
| Rerun B | 88.50% | 45.58% | 71.50% | 4.40% | 52.4935% |

The overall difference is **+1.9303 pp** for this fixed seed pair. The jobs isolate execution repeatability and do not estimate across-seed variation.

## Divergence diagnosis

The first observable difference from W52 is in parent 1. Both traces record loss **0.572306** at update 1. At update 2, the archived trace records **0.687457** and both reruns record **0.687441**. Parent 2 first differs at its third logged update. Each tail receives a parent that already differs, and both tails diverge in their first logged loss. The soup export is downstream of these differences.

Both reruns had different GPUs and independent compiler caches, and produced identical checkpoints and predictions. The measured strict runtime fields and parent boundary patch also match the archived W52 path. The historical path adds seed control, row tagging and stop handling through wrappers around the frozen trainer. The current path uses built-in seed and stop handling in `scripts/chat_sft.py` and regenerates the complete-row view. SHA-256 of all four regenerated index arrays matches the frozen W38/W42 arrays. The CPU probe ran the actual old and new packing generators and matched the input and target tensor hashes and schedule progress for the first **33 microbatches** per seed, covering two optimizer updates and the next prefetch for both parents and both tails. This rules out a packed-data difference through parent 1's first observable loss divergence. Among the ten compared executable/evaluator and validation files, the only line-ending-normalized text difference was `scripts/chat_sft.py`. The collector's raw file hash differences also count newline normalization.

The evidence locates the divergence in the numerical training path with matching inputs and schedule progress. These runs do not isolate a specific kernel, compiler-cache effect or trainer-wrapper difference. They establish no run-to-run drift on the tested L40S nodes using the current runner. The narrow reproducibility fix for that runner is to keep its existing strict wrapper and package the checkpoint it actually generates, with its new SHA-256 and measured score. Reproducing the older W52 bytes would require restoring and testing the frozen historical SFT execution path. W59 made no recipe or canonical grader entrypoint changes.

```bash
ssh kuma 'bash /scratch/bche/cs433-repro-split2-t50-05d4dc2/runner/collect.sh'
ssh kuma 'r=/scratch/bche/cs433-repro-split2-t50-05d4dc2; source "$r/runner/setup.sh"; "$python" "$r/runner/packing_probe.py" "$r"'
```
