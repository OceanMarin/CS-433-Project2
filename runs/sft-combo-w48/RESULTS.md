# W48 SFT combination study (`sft-combo-w48`)

**Pending `combo-all` results (`5252661_[0-5%6]`, queued on Kuma).** This study pre-queues the combination of three live SFT candidates on the frozen W2 d14 base under strict deterministic SFT across seeds **1, 2, 42, 3, 4, 5**: `stack512-short` (512-position whole-row parent with W38 boundary isolation and 1,416-update LR horizon), **Magicoder at 5 passes** (8,567 complete Python rows in the 512-position pool), and **`parent-gsm24`** (`gsm8k:24,mbpp:16,tinygsm:2,metamathqa:0.513`, tripling parent calculator exposure). Because the single-factor confirmations (W42, W44, W46) are not yet adjudicated, interpret W48 together with those single-factor results rather than as standalone evidence.

All 18 matching strict lineages for `stacked` (W34 recipe under strict mode), `stack512-short`, and `combo-nogsm` are reused read-only without retraining, and their 72 scored checkpoints are verified and hard-linked into `/scratch/bche/results/checkpoints/sft/sft-combo/`. Only the 6 seeds of `combo-all` are submitted for GPU training (`5252661_[0-5%6]`).

## Design and hypothesis

Why the combination could plausibly add points:
1. **`stack512-short`** removes 192/256-position truncation of longer math/code conversations, isolates packed conversations' attention, smear, and rotary positions (`boundaries.py`), and completes the parent LR warmdown at update 1,416.
2. **Magicoder (`magicoder:5`)** adds 8,567 complete Python rows (5 passes = 8,253,660 assistant targets in the pool) that cannot fit at 192 positions, addressing MBPP Easy's capability bottleneck while keeping overall parent capacity balanced.
3. **`parent-gsm24`** replaces roughly half of MetaMathQA slots (`1` -> `0.513`) with GSM8K (`8` -> `24`), raising GSM8K from 3.86% to 12.07% of `combo-all` pool assistant targets (17,781,768 / 147,291,752) to install calculator tool calls earlier without starving TinyGSM (69.05%) or Magicoder (5.60%).

| Arm | Parent seq / batch / micro | Parent horizon / stop | Parent mixture | Tail (all arms) |
|---|---:|---:|---|---|
| `stacked` | 256 / 384 / 24 | 1,416 / 1,416 | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | 192 / 512 / 32, `gsm8k:16,mbpp:8,tinygsm:0.125`, horizon 150, LR frac 0.4, stop 100, save every 25 |
| `stack512-short` | 512 / 192 / 12 (whole-row + W38 isolation) | 1,416 / 1,416 | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` | Same W34 tail |
| `combo-nogsm` | 512 / 192 / 12 (whole-row + W38 isolation) | 1,416 / 1,416 | `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1,magicoder:5` | Same W34 tail |
| `combo-all` | 512 / 192 / 12 (whole-row + W38 isolation) | 1,416 / 1,416 | `gsm8k:24,mbpp:16,tinygsm:2,metamathqa:0.513,magicoder:5` | Same W34 tail |

All four arms start from frozen W2 d14 step 4,737 (`/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14/model_004737.pt`, SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`), use strict W27 deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True, warn_only=False)`, math SDPA, FA3 disabled) on one `NVIDIA L40S` (`46068 MiB`, driver `560.35.03`), fresh optimizer (`--load-optimizer 0`) at both parent and tail, and evaluate tails **25 (primary, W34 recipe endpoint), 50, 75, and 100** with the unchanged official 638-item solver.

## Strict FLOP ledger (all endpoints <= 3e18)

Every lineage charges `1,139,543,640` FLOPs/position (`GPT.estimate_flops()`), `98,304` positions/update (`112,021,697,986,560` FLOPs/update), and zero RL or model-based data-selection FLOPs.

| Stage | Cumulative SFT updates | Exact total FLOPs (per lineage, all 4 arms) |
|---|---:|---:|
| W2 d14 base (step 4,737) | 0 | `2,830,116,177,932,451,840` |
| Parent (step 1,416) | 1,416 | `2,988,738,902,281,420,800` |
| Tail 25 (primary) | 1,441 | `2,991,539,444,731,084,800` |
| Tail 50 | 1,466 | `2,994,339,987,180,748,800` |
| Tail 75 | 1,491 | `2,997,140,529,630,412,800` |
| Tail 100 | 1,516 | `2,999,941,072,080,076,800` |

## Reuse and provenance

Note on W34 `stacked`: W34's original `5240271` / `5244031` runs used default (non-strict) SFT mode and are not reused here. The exact W34 `stacked` recipe under strict deterministic SFT on W2 is already completed across all 6 seeds in W38 (`5244026_0-2`) + W42 (`5251137_0,2,4` for tail-25 eval, `5251135_0,2,4` for seeds 3–5). Similarly, all 6 W2 seeds of `stack512-short` and `combo-nogsm` are already completed in strict mode across W38, W37, and W44.

| Arm | Seeds | Reused? | Train job(s) | Tail-25 eval job(s) | Checkpoint source root(s) |
|---|---|---|---|---|---|
| `stacked` | 1, 2, 42 | Yes (W38+W42) | `5244026_0..2` | `5251137_0,2,4` | `cs433-sft-redesign-stacked-e4c296a-w38` / `cs433-stack512-confirm-w42-bfcd01` |
| `stacked` | 3, 4, 5 | Yes (W42) | `5251135_0,2,4` | `5251135_0,2,4` | `cs433-stack512-confirm-w42-bfcd01` |
| `stack512-short` | 1, 2, 42 | Yes (W38+W44) | `5244026_3..5` | `5251235_0,2,4` | `cs433-sft-redesign-stacked-e4c296a-w38` / `cs433-magicoder-confirm-6a85a28-w44` |
| `stack512-short` | 3, 4, 5 | Yes (W44) | `5251233_0,2,4` | `5251233_0,2,4` | `cs433-magicoder-confirm-6a85a28-w44` |
| `combo-nogsm` | 1, 2, 42 | Yes (W37+W44) | `5244068_0..2` | `5251235_1,3,5` | `cs433-mbpp-lift-w37-magicoder512` / `cs433-magicoder-confirm-6a85a28-w44` |
| `combo-nogsm` | 3, 4, 5 | Yes (W44) | `5251233_1,3,5` | `5251233_1,3,5` | `cs433-magicoder-confirm-6a85a28-w44` |
| `combo-all` | 1, 2, 42, 3, 4, 5 | **No (W48)** | `5252661_[0-5%6]` | `5252661_[0-5%6]` | `cs433-sft-combo-w48-cf90f23` |

## CPU preflight and submission

- Scratch root: `/scratch/bche/cs433-sft-combo-w48-cf90f23`
- Archive root: `/scratch/bche/results/checkpoints/sft/sft-combo/<arm>-s<seed>-t<step>/` (72 reused checkpoint directories already hard-linked and verified against `SHA256SUMS`; 24 `combo-all` directories will be published upon job completion).
- `prepare.sh` verified `source.sha256` of W38 original, W38 stacked, W37 magicoder512, W42, and W44, `inputs.sha256`, `combo-all` pool capacity (`219,132,083` rendered tokens across 5 sources vs `139,527,792` upper bound), and all 72 evaluations on the 18 reused lineages.
- `submit.sh` submitted `5252661_[0-5%6]` (`-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G -t 02:00:00`, max 6 concurrent). Matched W44 tasks took 43–45 min per seed once allocated.

## Pending results

Full paired comparisons with `combo-all` await completion of `5252661_[0-5%6]`. At submission, the 18 reused strict lineages (all 6 seeds verified) scored:

| Tail | Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Seed SD (pp) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 25 (primary) | `stacked` | 41.11% | 53.50% | 38.66% | 67.33% | 4.95% | 2.51 |
| 25 (primary) | `stack512-short` | 43.00% | 60.58% | 40.59% | 65.33% | 5.49% | 0.71 |
| 25 (primary) | `combo-nogsm` | 43.63% | 59.83% | 38.66% | 69.08% | 6.96% | 1.94 |
| 50 | `stacked` | 40.11% | 55.00% | 38.44% | 62.42% | 4.58% | 3.28 |
| 50 | `stack512-short` | 40.47% | 56.83% | 37.87% | 63.17% | 4.03% | 2.85 |
| 50 | `combo-nogsm` | 43.53% | 62.92% | 38.66% | 63.58% | 8.97% | 2.74 |
| 75 | `stacked` | 38.60% | 50.17% | 36.05% | 64.50% | 3.66% | 5.23 |
| 75 | `stack512-short` | 39.11% | 52.08% | 37.76% | 62.58% | 4.03% | 1.88 |
| 75 | `combo-nogsm` | 42.54% | 62.92% | 36.39% | 63.17% | 7.69% | 2.43 |
| 100 | `stacked` | 39.72% | 53.08% | 36.51% | 65.08% | 4.21% | 3.35 |
| 100 | `stack512-short` | 41.62% | 59.25% | 40.59% | 63.17% | 3.48% | 1.92 |
| 100 | `combo-nogsm` | 42.70% | 62.25% | 37.41% | 64.17% | 6.96% | 3.07 |

## Reproduction and collection

Stage `runs/sft-combo-w48/` as `$SCRATCH_ROOT/runner/`, then run `bash "$SCRATCH_ROOT/runner/prepare.sh"` and `bash "$SCRATCH_ROOT/runner/submit.sh"`.

Collect and render the full six-seed report once `5252661_[0-5%6]` completes:

```bash
ssh kuma 'bash /scratch/bche/cs433-sft-combo-w48-cf90f23/runner/collect.sh'
```
