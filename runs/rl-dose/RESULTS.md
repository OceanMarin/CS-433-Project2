# W54 RL dose and target sweep on the best single-lineage recipes

**Pending Kuma execution.** Preflight passed and all four dependent Slurm arrays (`5264633`, `5264635`, `5264637`, `5264639`) are queued on `l40s` under `--qos=academic`.

## Design

This study tests whether fixed-pipeline RL (`scripts.chat_rl`) improves the two strongest single-lineage recipes—W42 `stack512` on W2 (`d14`, seed 42) and W38 `stack512-short` on `d14-check/d14-20-40-40-s123`—and diagnoses its effect on Arithmetic calculator habits and MBPP Easy failure modes.

- **Read-only deterministic parent reuse:** All six 1,416-update parent checkpoints are reused read-only (`w2-stack512-s{1,2,42}` from W38 `/scratch/bche/cs433-sft-redesign-e4c296a-w38/runs/` and `s123-stack512-short-s{1,2,42}` from `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs/`). Preflight verified `parent/rank-0.json` (`deterministic=True`, `world_size=1`, `fa3=False`, `math_sdp=True`) and SHA-256 checksums for all six parents.
- **Stage 0 (`5264633_[0-5%6]`):** Trains the strict deterministic 25-update tail (`gsm8k:16,mbpp:8,tinygsm:0.125`, 192 positions, batch 512, horizon 150, LR frac 0.4, fresh optimizer, W27 `adapter.py deterministic`) for all 6 `(base, seed)` pairs, verifies deterministic reproduction against W38/W42 archived tail-25 weights, and runs both stock `scripts.evaluate` (638 items) and `trace_replay.py` (`TracedLM`, 0 mismatches asserted) to serve as exact matched no-RL controls.
- **Stage 1 (`5264635_[0-17%6]`, `afterok:5264633`):** Six RL arms on W2 `stack512` tail-25 (seeds `1, 2, 42`):
  - Math-only RL dose sweep: `1M`, `3M`, `5M` math tokens (`6M` adjusted down to `5M` so `C_total <= 3e18` strictly after tail 25).
  - Code-only RL dose sweep: `1M`, `3M`, `5M` code tokens.
- **Stage 2 (`5264637_[0-2%3]`, `afterok:5264635`):** Dependent Gate 1 picks the highest-scoring Stage 1 arm's total token dose `D* in {1M, 3M, 5M}` by 3-seed mean official score and runs a 50/50 math+code mix (`D*/2` math + `D*/2` code) on W2 `stack512` (seeds `1, 2, 42`).
- **Stage 3 (`5264639_[0-2%3]`, `afterok:5264637`):** Dependent Gate 2 picks the single highest-scoring W2 RL arm across Stages 1–2 and ports that exact `(math_tokens, code_tokens)` budget to `s123 stack512-short` tail-25 (seeds `1, 2, 42`).
- **Fixed RL rules & archiving:** Uses stock `scripts.chat_rl`, `nanochat/rl.py`, `nanochat/rl_exclude.json`, and `scripts.prepare_data --rl` manifests (`gsm8k`, `tinygsm`, `mbpp`). Every scored RL checkpoint is verified strictly `<= 3,000,000,000,000,000,000` FLOPs (no 5% tolerance) and hard-linked with `SHA256SUMS` under `/scratch/bche/results/checkpoints/rl/rl-dose/`.

## Planned FLOP ledgers (`scripts.plan_budget`)

Model `d14` has `estimate_flops() = 1,139,543,640` FLOPs/position. Pretraining (4,737 × 524,288) = `2,830,116,177,932,451,840`; Parent SFT (1,416 × 98,304) = `158,622,724,348,968,960`; Tail 25 SFT (25 × 98,304) = `2,800,542,449,664,000`; Pre-RL cumulative = `2,991,539,444,731,084,800` FLOPs (`99.718%` of `3e18`, leaving `8,460,555,268,915,200` FLOPs for RL). Using `rl.COST_PER_TOKEN = 1.35` (`1,538,383,914` FLOPs/RL token):

| Arm | Math tokens | Code tokens | Planned `C_RL` (FLOPs) | Planned `C_total` (FLOPs) | % of `3e18` | Headroom (FLOPs) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `tail25-control` | 0 | 0 | 0 | 2,991,539,444,731,084,800 | 99.718% | 8,460,555,268,915,200 | OK |
| `math-1m` | 1,000,000 | 0 | 1,538,383,914,000,000 | 2,993,077,828,645,084,800 | 99.769% | 6,922,171,354,915,200 | OK |
| `math-3m` | 3,000,000 | 0 | 4,615,151,742,000,000 | 2,996,154,596,473,084,800 | 99.872% | 3,845,403,526,915,200 | OK |
| `math-5m` | 5,000,000 | 0 | 7,691,919,570,000,000 | 2,999,231,364,301,084,800 | 99.974% | 768,635,698,915,200 | OK |
| `code-1m` | 0 | 1,000,000 | 1,538,383,914,000,000 | 2,993,077,828,645,084,800 | 99.769% | 6,922,171,354,915,200 | OK |
| `code-3m` | 0 | 3,000,000 | 4,615,151,742,000,000 | 2,996,154,596,473,084,800 | 99.872% | 3,845,403,526,915,200 | OK |
| `code-5m` | 0 | 5,000,000 | 7,691,919,570,000,000 | 2,999,231,364,301,084,800 | 99.974% | 768,635,698,915,200 | OK |
| `mix-1m` (if 1M selected) | 500,000 | 500,000 | 1,538,383,914,000,000 | 2,993,077,828,645,084,800 | 99.769% | 6,922,171,354,915,200 | OK |
| `mix-3m` (if 3M selected) | 1,500,000 | 1,500,000 | 4,615,151,742,000,000 | 2,996,154,596,473,084,800 | 99.872% | 3,845,403,526,915,200 | OK |
| `mix-5m` (if 5M selected) | 2,500,000 | 2,500,000 | 7,691,919,570,000,000 | 2,999,231,364,301,084,800 | 99.974% | 768,635,698,915,200 | OK |

## Kuma provenance

- Scratch root: `/scratch/bche/cs433-rl-dose-w54`
- Archive root: `/scratch/bche/results/checkpoints/rl/rl-dose`
- Reused deterministic parent SHA-256 (`model_001416.pt`):
  - `w2/s1`: `0bc162187234701b94f196d8f46e67f7c8bfd1d6281b26ad36b2feb764c43e83`
  - `w2/s2`: `dc62978a04c26a691b1275848509a0500145e8035cb3e6269a9004926a8c8c9b`
  - `w2/s42`: `fb44f1befabb83d62a0f0bdb8896a0037f140ee967d4efa412bc6ee67c901468`
  - `s123/s1`: `604cd0e632bf84f0944bb10725554f6907269c6e165a57dd905c48d875c3b020`
  - `s123/s2`: `66fbbb29fdd5e69322150005e785e1ae3fc707c23f04b0d8ac5a2e27830aa727`
  - `s123/s42`: `e79ad329bba2cfcf1c8bea91dcfa9bf367532d24ea3a084c831be9c519160377`

| Stage | Slurm Job ID | Array & Throttle | Dependency | Time Limit | Purpose |
|---|---|---|---:|---:|---|
| `stage0` | `5264633` | `0-5%6` | — | 00:25:00 | 6 deterministic tail-25 baselines + official eval + trace replay |
| `stage1` | `5264635` | `0-17%6` | `afterok:5264633` | 01:00:00 | W2 Math (1M/3M/5M) & Code (1M/3M/5M) RL dose sweep |
| `stage2` | `5264637` | `0-2%3` | `afterok:5264635` | 01:00:00 | Gate 1: 50/50 Math+Code mix at best Stage 1 total dose |
| `stage3` | `5264639` | `0-2%3` | `afterok:5264637` | 01:00:00 | Gate 2: Port best W2 arm to `s123 stack512-short` |

## Pending results

Results will be populated once all four stages settle on Kuma. Collection command:

```bash
ssh kuma 'bash /scratch/bche/cs433-rl-dose-w54/runner/collect.sh'
```
