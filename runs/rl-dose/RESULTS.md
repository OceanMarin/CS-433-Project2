# W54 RL dose and target sweep on the best single-lineage recipes

**Closed out after Stage 1 runner failures (do not resubmit; code RL dose covered by W53/W55).** Stage 0 (`5264633_0-5`) completed all six deterministic 25-update tail controls (`43.45%` three-seed mean on W2 `stack512`; `45.27%` on `s123 stack512-short`). All 18 tasks of Stage 1 (`5264635_0-17`) exited `FAILED (1:0)` due to a strict integer vs. float64 ULP ledger assertion in `verify.py` (and an in-place `run.sh` overwrite during live execution of tasks 12–17), and the `stage1r` recovery array (`5267750`) failed on tasks `0–11, 13` due to non-idempotent `ln -sT` symlink creation. Stages 2 (`mix-best`) and 3 (`s123-best`) never ran. Per coordinator direction, the RL arms are closed out without resubmission to preserve GPU quota for W53/W55. Five Stage 1 code-RL runs (`code-5m` seeds 1, 2, 42 and `code-3m` seeds 1, 42) completed official evaluation and archiving prior to script exit and are reported separately below; `math-1m`, `math-3m`, `math-5m`, `code-1m`, `code-3m` (seed 2), `mix-best`, and `s123-best` are **not evaluated / not run**.

## Stage 0 control results (tail 25, matched no-RL baselines)

All six deterministic 25-update tails ran from verified read-only 1,416-update deterministic parents (`w2-stack512` and `s123-stack512-short`, seeds `1, 2, 42`, strict `adapter.py deterministic`, `2,991,539,444,731,084,800` FLOPs = `99.718%` of `3e18`), followed by stock `scripts.evaluate` (638 items) and `trace_replay.py` (`TracedLM`, `0` mismatches). The `s123` tail-25 weights reproduced W38's `model_000025.pt` SHA-256 digests byte-for-byte on all three seeds; the `w2` tail-25 weights differed in hash from W38/W42 (`43.45%` vs. W42's `43.39%` on seeds `1, 2, 42`).

| Base | Arm | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Seed SD | Seeds (1 / 2 / 42) | Total FLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `w2` (`stack512`) | `tail25` | 43.45% | 58.67% | 41.04% | 71.17% | 2.93% | 3.49 | 45.91% / 44.98% / 39.46% | 2,991,539,444,731,084,800 |
| `s123` (`stack512-short`) | `tail25` | 45.27% | 68.17% | 42.40% | 66.83% | 3.66% | 3.62 | 45.34% / 41.61% / 48.85% | 2,991,539,444,731,084,800 |

### Stage 0 Arithmetic calculator trace taxonomy (pooled 600 items across seeds 1, 2, 42)

| Base | Arm | No call (mean / 200; seeds 1/2/42) | Multi-call or decomp | Rejected | Correct expr & ans | Swapped | Wrong op | Transcr. | Copy fail | Called acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w2` | `tail25` | 53.0 (37 / 55 / 67) | 64 | 1 | 320 | 1 | 28 | 10 | 17 | 77.32% |
| `s123` | `tail25` | 46.0 (51 / 73 / 14) | 60 | 0 | 363 | 11 | 14 | 9 | 5 | 83.98% |

### Stage 0 MBPP Easy failure categories (pooled 273 trials across seeds 1, 2, 42)

| Base | Arm | Pass | Wrong answer | Runtime | Syntax | Probable trunc | Signature | Func name | Format |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `w2` | `tail25` | 8 (2.93%) | 121 | 68 | 45 | 9 | 16 | 6 | 0 |
| `s123` | `tail25` | 10 (3.66%) | 131 | 74 | 38 | 6 | 9 | 5 | 0 |

## RL arms status and partial Stage 1 observations

| Base | Arm | Requested RL tokens (math / code) | Status | Overall (seeds 1 / 2 / 42) | Δ vs `tail25` (pp) | Item 95% CI | Seed 95% CI |
|---|---|---|---|---|---|---:|---|---|
| `w2` | `math-1m` | 1,000,000 / 0 | **Not evaluated** (RL checkpoint saved; `verify_rl` + `stage1r` failed) | — | — | — | — |
| `w2` | `math-3m` | 3,000,000 / 0 | **Not evaluated** (RL checkpoint saved; `verify_rl` + `stage1r` failed) | — | — | — | — |
| `w2` | `math-5m` | 5,000,000 / 0 | **Not evaluated** (RL checkpoint saved; `verify_rl` + `stage1r` failed) | — | — | — | — |
| `w2` | `code-1m` | 0 / 1,000,000 | **Not evaluated** (RL checkpoint saved; `verify_rl` + `stage1r` failed) | — | — | — | — |
| `w2` | `code-3m` | 0 / 3,000,000 | **Incomplete (2/3)** (`s1` 45.57%, `s42` 39.05% evaluated/archived; `s2` not evaluated) | — | — | — | — |
| `w2` | `code-5m` | 0 / 5,000,000 | **Evaluated & archived (3/3)** (exited 1 after `done` due to in-place `run.sh` edit) | 43.33% (46.18% / 45.32% / 38.50%) | −0.12 | [−1.11, +0.88] | [−1.92, +1.69] |
| `w2` | `mix-best` | Gate 1 (D*/2 + D*/2) | **Not run** (Stage 2 cancelled on failed dependency) | — | — | — | — |
| `s123` | `s123-best` | Gate 2 (best W2 arm) | **Not run** (Stage 3 cancelled on failed dependency) | — | — | — | — |

On the completed `w2` `code-5m` panel (`43.33%` vs. `43.45%` matched `tail25`), subset means were Arithmetic `59.67%` (+1.00 pp; no-call mean `52.3` [`29/57/71`], multi-call `51`, called acc `78.56%`), GSM8K Easy `41.04%` (+0.00 pp), Python Math `69.33%` (−1.83 pp), and MBPP Easy `3.30%` (+0.37 pp; `9` pass, `119` wrong_answer, `79` runtime, `47` syntax, `3` probable_truncation, `11` signature, `5` function_name). All five archived RL checkpoints (`code-3m` `s1/s42` and `code-5m` `s1/s2/s42`) satisfied `<= 3e18` (`2.99611e18`–`2.99918e18` FLOPs).

## Failure root-cause analysis

1. **`5264635_0-11, 13` (`verify.py:verify_rl` float64 ULP mismatch):** Line 265 of `verify.py` originally checked `assert total_flops == int(before["train_flops"]) + int(stage["flops"])`. Because `nanochat/compute.py` accumulates `train_flops` as an IEEE-754 `float64` (`~2.99e18`, where 1 ULP = `512` FLOPs), `int(a + b)` differed from `int(a) + int(b)` by `-216` FLOPs on `math-1m-w2-s1` (`before = 2.991539444731085e18`, `stage = 1585910917213400.0`, `train_flops = 2.993125355648298e18`). All 13 tasks had already completed `scripts.chat_rl` (`<= 2.999208e18` FLOPs) before failing on this assertion.
2. **`5264635_12, 14-17` (in-place overwrite of running `run.sh`):** When `verify.py` and `run.sh` were patched on disk while tasks `12, 14–17` were mid-RL, those tasks passed the fixed `verify_rl` (`ledger["train_flops"] == float(before) + float(stage)`), completed `scripts.evaluate`, `trace_replay.py`, `archive-rl`, and wrote `$out/done`, then aborted at the end of `case` with `run.sh: line 133: selected: unbound variable` because replacing `run.sh` shifted the byte offset read by the active `bash` interpreter.
3. **`stage1r` `5267750_0-11, 13` (non-idempotent `ln -sT` on retry):** When `stage1r` (`5267750`) ran to evaluate the already-trained checkpoints of slots `0–11, 13`, `run.sh` executed `ln -sT "$root/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"`, failing immediately (12–16s) with `File exists` because `5264635` had already created those symlinks. (`5267750_12, 14-17` saw `$out/done` and exited `0`.) Fixed in local [run.sh](run.sh) (`ln -sfn`) without resubmitting.
4. **Stage 2 (`5264637`, `5267751`) and Stage 3 (`5264639`, `5267752`):** Cancelled because their `afterok` upstream dependencies never succeeded.

## Design and planned FLOP ledgers (`scripts.plan_budget`)

Model `d14` has `estimate_flops() = 1,139,543,640` FLOPs/position. Pretraining (4,737 × 524,288) = `2,830,116,177,932,451,840`; Parent SFT (1,416 × 98,304) = `158,622,724,348,968,960`; Tail 25 SFT (25 × 98,304) = `2,800,542,449,664,000`; Pre-RL cumulative = `2,991,539,444,731,084,800` FLOPs (`99.718%` of `3e18`, leaving `8,460,555,268,915,200` FLOPs for RL). Using `rl.COST_PER_TOKEN = 1.35` (`1,538,383,914` FLOPs/RL token), `6M` tokens was adjusted down to `5M` to fit strictly `<= 3e18` after tail 25:

| Arm | Math tokens | Code tokens | Planned `C_RL` (FLOPs) | Planned `C_total` (FLOPs) | % of `3e18` | Headroom (FLOPs) |
|---|---:|---:|---:|---:|---:|---:|
| `tail25-control` | 0 | 0 | 0 | 2,991,539,444,731,084,800 | 99.718% | 8,460,555,268,915,200 |
| `math-1m` / `code-1m` / `mix-1m` | 1M / 0 / 0.5M | 0 / 1M / 0.5M | 1,538,383,914,000,000 | 2,993,077,828,645,084,800 | 99.769% | 6,922,171,354,915,200 |
| `math-3m` / `code-3m` / `mix-3m` | 3M / 0 / 1.5M | 0 / 3M / 1.5M | 4,615,151,742,000,000 | 2,996,154,596,473,084,800 | 99.872% | 3,845,403,526,915,200 |
| `math-5m` / `code-5m` / `mix-5m` | 5M / 0 / 2.5M | 0 / 5M / 2.5M | 7,691,919,570,000,000 | 2,999,231,364,301,084,800 | 99.974% | 768,635,698,915,200 |

## Provenance and realized FLOP ledgers

- Scratch root: `/scratch/bche/cs433-rl-dose-w54`
- Archive root: `/scratch/bche/results/checkpoints/rl/rl-dose`
- Reused deterministic parent SHA-256 (`model_001416.pt`, `parent/rank-0.json` `deterministic=True`):
  - `w2/s1`: `0bc162187234701b94f196d8f46e67f7c8bfd1d6281b26ad36b2feb764c43e83`
  - `w2/s2`: `dc62978a04c26a691b1275848509a0500145e8035cb3e6269a9004926a8c8c9b`
  - `w2/s42`: `fb44f1befabb83d62a0f0bdb8896a0037f140ee967d4efa412bc6ee67c901468`
  - `s123/s1`: `604cd0e632bf84f0944bb10725554f6907269c6e165a57dd905c48d875c3b020`
  - `s123/s2`: `66fbbb29fdd5e69322150005e785e1ae3fc707c23f04b0d8ac5a2e27830aa727`
  - `s123/s42`: `e79ad329bba2cfcf1c8bea91dcfa9bf367532d24ea3a084c831be9c519160377`

| Base | Arm | Seed | Step | Code tokens | `C_RL` (FLOPs) | Total FLOPs | % of `3e18` | Archived model SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `w2` | `tail25` | 1 / 2 / 42 | 25 | 0 | 0 | 2,991,539,444,731,084,800 | 99.718% | — (stage 0 control) |
| `s123` | `tail25` | 1 / 2 / 42 | 25 | 0 | 0 | 2,991,539,444,731,084,800 | 99.718% | — (stage 0 control) |
| `w2` | `code-3m` | 1 | 61 | 3,041,630 | 4,610,146,769,955,840 | 2,996,149,591,501,040,640 | 99.872% | `f84c330125f192f58a0398993d6d19f5afe582a1889174c8544ad3a62d27c8a3` |
| `w2` | `code-3m` | 42 | 60 | 3,014,059 | 4,569,110,296,215,552 | 2,996,108,555,027,300,352 | 99.870% | `3da83cb8c2fdaf7b4f5e937a1eba9eed4ac71e88f48931b48e580526e5dc2d0f` |
| `w2` | `code-5m` | 1 | 101 | 5,050,462 | 7,639,302,908,040,840 | 2,999,178,747,639,125,504 | 99.973% | `584ee5a8c888321065b5af236b78d6e4d7fccbc1926c3e4200bde088071649fa` |
| `w2` | `code-5m` | 2 | 101 | 5,036,106 | 7,621,121,556,415,240 | 2,999,160,566,287,500,288 | 99.972% | `30801695baeb465b8028f29ca26879b58969369d637aa9c5f4b70b90ef85e938` |
| `w2` | `code-5m` | 42 | 100 | 5,013,934 | 7,592,158,762,007,800 | 2,999,131,603,493,092,352 | 99.971% | `2bc11a12212eb6de703ffa521124dc2fc22564405d5e30ed4666eaf48d2554ff` |

## Kuma job table

| Job ID | Name | Final State | Outcome Summary |
|---|---|---|---|
| `5264633_[0-5]` | `w54-stage0` | `COMPLETED` (`0:0`) | All 6 tail-25 baselines trained, verified, evaluated, and traced (`00:02:56`–`00:06:10`) |
| `5264635_[0-17]` | `w54-stage1` | `FAILED` (`1:0`) | Tasks `0–11, 13` saved RL weights then hit `verify.py` float64 ULP assert; tasks `12, 14–17` evaluated/archived & wrote `done` then hit shifted `run.sh` line 133 |
| `5264637_[0-2]` | `w54-stage2` | `CANCELLED` | Cancelled after `5264635` failure |
| `5264639_[0-2]` | `w54-stage3` | `CANCELLED` | Cancelled after `5264635` failure |
| `5267750_[0-17]` | `w54-stage1r` | `FAILED` (`1:0`) on `0–11, 13`; `COMPLETED` on `12, 14–17` | Tasks `0–11, 13` failed on existing `tokenizer` symlink (`ln -sT`); `12, 14–17` skipped via `done` |
| `5267751_[0-2]` | `w54-stage2` | `CANCELLED` | Cancelled after `5267750` failure |
| `5267752_[0-2]` | `w54-stage3` | `CANCELLED` | Cancelled after `5267750` failure |
