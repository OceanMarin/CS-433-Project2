# W60b MBPP SFT-tail screen (`runs/mbpp-tails/`)

**Status: Not run (stopped before Slurm submission).** Zero Kuma training or evaluation jobs were submitted, and no new `/scratch/bche/cs433-mbpp-tails-*` directory was created. Work was halted per coordinator direction after code RL lifted MBPP Easy from **4.40%** to **13.19%** (`53.10%` overall, [runs/rl-soup/BRIEF.md](../rl-soup/BRIEF.md)), making SFT-tail changes for MBPP lower priority while Kuma `l40s` GPU quota is saturated.

## Planned arm design

Both arms keep the frozen W2 d14 pretraining base (`model_004737.pt`, SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`, `2,830,116,177,932,451,840` FLOPs) and unchanged `stack512` `split2-t50` parents (`708` updates on a `1,110` horizon, `max_seq_len=512`, `device_batch_size=12`, `batch_size=192`, `init_lr_frac=0.8`, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`) under the current deterministic runner ([`runs/experiment-split2-t50.sh`](../experiment-split2-t50.sh)), modifying only the two `50`-update SFT tails (`150` horizon, `init_lr_frac=0.4`, `warmdown_ratio=0.5`, LRs `0.3/0.008/0.02`, fresh optimizer):

| Arm | Tail sequence / batch | Positions / update | Tail mixture | Planned replicates | Exact ledger (FLOPs) |
|---|---|---|---|---|---|
| Control (`w59-split2-t50-r01` / 6-soup W2 panel) | `192` / `512` (`micro=32`) | `98,304` | `gsm8k:16,mbpp:8,tinygsm:0.125` | Submitted `r01` (`52.4935%`, MBPP `4.40%`); 6-soup panel (`46.19%`, MBPP `6.96%`) | `2,999,941,072,080,076,800` |
| **Arm A** (complete-row 384 tail) | `384` / `256` (`micro=16`) | `98,304` | `gsm8k:16,mbpp_384:8,tinygsm_384:0.125` | 3 soups (`r01`–`r03`, Not run) | `2,999,941,072,080,076,800` |
| **Arm B** (`magicoder_short` tail) | `192` / `512` (`micro=32`) | `98,304` | `gsm8k:16,mbpp:4,magicoder_short:2,tinygsm:0.125` | 3 soups (`r01`–`r03`, Not run) | `2,999,941,072,080,076,800` |

### Planned replicate seeds and read-only parent reuse

Each arm planned three soups reusing parents across arms (only tails differ between Arm A and Arm B):

| Replicate | Shared parents (seeds & status) | Arm A tail seeds | Arm B tail seeds |
|---|---|---|---|
| `r01` (paired vs `52.49%`) | `52131`, `52132` — verified read-only on Kuma in `rerun-a` (`4cba30de90b220f9bf4d7d63e019ba6925c11400081b355d13d6fe4af7f13dd2`, `47057993f50954558e7d2fd552f500dd09f7cb964fff3bbd49bf0e4b7896e0d8`) | `52133`, `52134` | `52133`, `52134` |
| `r02` (fresh block, Not trained) | `92101`, `92102` (train once, share read-only) | `92103`, `92104` | `92113`, `92114` |
| `r03` (fresh block, Not trained) | `92201`, `92202` (train once, share read-only) | `92203`, `92204` | `92213`, `92214` |

## Prepared filter specs and verified Kuma row counts

Deterministic `scripts.prepare_data` filter rules (`data_flops = 0`, zero validation items) and config were prepared in [`filters.py`](filters.py) and [`data-config.json`](data-config.json). Full `scripts.prepare_data` output directories were not built because the study was stopped before submission; instead, a read-only token/AST audit was run on the frozen Kuma catalog SFT splits under `/scratch/bche/cs433-weight-averaging-0d48585-w52/nanochat/data/sft/` (raw parquet shards verified cached offline on Kuma under `task_data/`):

| Catalog source | Filter rule ([`filters.py`](filters.py)) | Raw / split inspected | Verified passing count | Notes |
|---|---|---|---:|---|
| `mbpp_384` (`mbpp`) | `fit_384`: complete conversation `len(ids) <= 385` ending in `<|assistant_end|>` | `mbpp/train.jsonl` (`446`), `mbpp/val.jsonl` (`23`) | **443 / 446** (`99.33%`) train; **23 / 23** (`100%`) val | At `<= 193` tokens only **346 / 446** (`77.58%`) train and **15 / 23** val are complete |
| `tinygsm_384` (`tinygsm`) | `fit_384`: complete conversation `len(ids) <= 385` ending in `<|assistant_end|>` | `tinygsm/train.jsonl` (`300,000` total; first `50,000` sampled) | **47,515 / 50,000** (`95.03%`) | At `<= 193` tokens only **14,861 / 50,000** (`29.72%`) in the first 50k are complete |
| `magicoder_short` (`magicoder`) | `magicoder_short`: single `python` code fence, `<= 400` non-code chars, top-level stdlib imports + single `ast.FunctionDef` (`>= 1` arg, non-`None` `return`), `len(ids) <= 257` ending in `<|assistant_end|>` | `magicoder/train.jsonl` (`37,784`) | **79 / 37,784** (`<= 257` tok); **12 / 37,784** (`<= 193` tok) | Strict prose (`<= 400` non-code chars) + `<= 257` token cap leaves only 79 rows (`12` at `<= 193` tokens); if this arm is ever revisited, the prose/length cap would need relaxation before building with `scripts.prepare_data` |

## Reference baselines (verified read-only)

- Submitted `w59-split2-t50-r01` (`/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/evaluation.json`, predictions also verified present on Kuma): **52.4935%** overall (Arithmetic **88.50%**, GSM8K Easy **45.58%**, Python Math **71.50%**, MBPP Easy **4.40%**).
- Six-soup W2 `split2-t50` panel ([`runs/weight-averaging/w52/w52b/RESULTS.md`](../weight-averaging/w52/w52b/RESULTS.md)): **46.19%** mean, **3.24 pp** SD (Arithmetic **66.75%**, GSM8K Easy **42.29%**, Python Math **68.75%**, MBPP Easy **6.96%**).

## Outcome

- **Jobs submitted:** None (`0`).
- **Next action:** None required unless reopened; all study files remain uncommitted in `runs/mbpp-tails/`.
