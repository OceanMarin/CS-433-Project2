# W53 RL on top of the split2 soup

**Pending.** Four RL placements and mixtures are queued against a matched shortened no-RL control (`no-rl-control`) and the frozen W41b `split2` reference (`47.76%` mean across three soups: `48.88% / 47.28% / 47.11%`, SD `0.97` pp, `2,999,941,072,080,076,800` FLOPs).

## Design and RL budget (`scripts.plan_budget`)

- **Model (`d14`):** `estimate_flops()` = **1,139,543,640** FLOPs per training position.
- **Frozen W2 base (`d14:4737`):** `2,483,552,256` tokens = **2,830,116,177,932,451,840** FLOPs (`94.34%` of `B = 3e18`).
- **SFT cost:** Each update (`512 × 192 = 98,304` positions) costs **112,021,697,986,560** FLOPs.
- **RL cost (`scripts.plan_budget`, `rl.COST_PER_TOKEN = 1.35`):** **1,538,383,914** FLOPs per RL token.
- **Chosen RL budget:** **40,000,000 (40M) RL tokens** per soup (`61,535,356,560,000,000` planned FLOPs = **2.05%** of `B`, within the `2–4%` window).
- **SFT funding:** Both `stack512` parents are shortened from `733` to **457 updates** (proportional LR horizon `round(2220 × 457 / 1416) = 716`), while preserving both `25`-update tails (`192` positions, batch `512`, `horizon 150`, `init_lr_frac 0.4`, fresh optimizer). Across the two lineages this removes **552 SFT updates** (`276` per parent; `1,516 → 964` updates = `61,835,977,288,581,120` FLOPs freed) and leaves **359,548,648,504,320 FLOPs** (`~233,718` planned RL tokens) of headroom below the strict `3e18` cap even at `1.35×`, absorbing RL rollout step-boundary overshoot (especially across the four domain boundaries in `rl-then-soup`).

```text
Budget B = 3.00e+18 FLOPs
  C_pretrain policy pretraining   2.48e+09 tokens (15.1 tokens/param)   2.830e+18   94.34%
  C_SFT      policy sft           964 steps x 96 x 1024 tokens           1.080e+17    3.60%
  C_RL       policy rl            2e+07 math + 2e+07 code RL tokens      6.154e+16    2.05%
  C_total                                                                3.000e+18   99.99%   OK, within budget
```

## Arms and exact planned ledgers

Within each replicate, all five arms share the exact same two shortened SFT lineages (`457`-update strict `stack512` parent + `25`-update tail) trained from the frozen W2 `d14:4737` base via the W27/W38 deterministic adapter.

| Arm | Placement | Math RL tokens | Code RL tokens | SFT updates (removed) | Pre-RL FLOPs | Planned total FLOPs |
|---|---|---:|---:|---:|---:|---:|
| `no-rl-control` | Shortened `split2` soup (no RL) | 0 | 0 | 964 (552) | 2,938,105,094,791,495,680 | 2,938,105,094,791,495,680 |
| `soup-then-rl-math` | Soup, then math RL | 40,000,000 | 0 | 964 (552) | 2,938,105,094,791,495,680 | 2,999,640,451,351,495,680 |
| `soup-then-rl-code` | Soup, then code RL | 0 | 40,000,000 | 964 (552) | 2,938,105,094,791,495,680 | 2,999,640,451,351,495,680 |
| `soup-then-rl-mix` | Soup, then 50/50 RL | 20,000,000 | 20,000,000 | 964 (552) | 2,938,105,094,791,495,680 | 2,999,640,451,351,495,680 |
| `rl-then-soup` | 2 × (10M math + 10M code RL), then soup | 20,000,000 | 20,000,000 | 964 (552) | 2,938,105,094,791,495,680 | 2,999,640,451,351,495,680 |

- **Disjoint SFT seeds:** Replicate 1 (`r01`): `(53101, 53102)`; Replicate 2 (`r02`): `(53201, 53202)`; Replicate 3 (`r03`, gated): `(53301, 53302)`.
- **RL pipeline:** Stock `scripts.chat_rl`, `nanochat/rl.py`, and `nanochat/rl_exclude.json` unchanged, using frozen `prepare_data --rl` artifacts from `/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl`.
- **Two-replicate screen + dependent gate:** Screen `r01` and `r02` across all 5 arms (`no-rl-control` + 4 RL arms). An RL arm advances to `r03` if its 2-replicate terminal mean reaches **≥ 47.0%** or beats the 2-replicate `no-rl-control` mean by **≥ +1.0 pp** within the strict `3e18` cap.
- **Endpoints & diagnostics:** Primary endpoint is the terminal official 638-item score vs matched `no-rl-control` and vs W41b `split2` (`47.76%`), with 20,000 stratified paired item bootstrap resamples, per-subset deltas, midpoint (`~20M` RL tokens) diagnostics reported separately, and Arithmetic calculator call behavior captured via `w5-capture.py` (wrapping `MeteredLM` read-only with no change to solver behavior).

## Kuma provenance

- **Scratch root:** `/scratch/bche/cs433-rl-soup-0d48585-w53`
- **Hard-linked weights archive:** `/scratch/bche/results/checkpoints/rl/rl-soup/<arm>-r0{1,2,3}/` (with `ingredients.json` and `SHA256SUMS`)
- **Runner:** `runs/rl-soup/` (`setup.sh`, `prepare.sh`, `study.py`, `run.sh`, `submit.sh`, `collect.sh`, `watch.py`)

| Job | Stage | Scope | State at submission |
|---|---|---|---|
| `5264670_[0-3%6]` | `sft-screen` | 4 strict shortened SFT branches (`r01`, `r02`) | Pending (Priority) |
| `5264672_[0-1%6]` | `ctrl-screen` | Build, evaluate, and publish `no-rl-control-r0{1,2}` | Pending (`afterok:5264670`) |
| `5264673_[0-7%6]` | `rl-screen` | 8 RL runs + midpoint & terminal evals (`r01`, `r02`) | Pending (`afterok:5264672`) |
| `5264674` | `gate` | Evaluate 2-rep gate; submit `sft-r03` / `ctrl-r03` / `rl-r03` if eligible | Pending (`afterok:5264673`) |

```bash
ssh kuma 'bash /scratch/bche/cs433-rl-soup-0d48585-w53/runner/collect.sh'
```

## Pending results

Screen and gated evaluations are queued on Kuma (`-A cs-433 --qos=academic -p l40s`, throttled `%6`). Results will be updated once the watcher wakes on completion.
