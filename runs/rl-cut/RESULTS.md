# W55 large RL budget funded by shorter pretraining

**Verdict (2026-12-11): Negative at full RL budget (`final`); `cut20` gate NOT PASSED.** Reallocating ~10% pretraining compute (`cut10`: 4,263 updates, `2.547e18` FLOPs) to ~188M RL tokens (`~2.82–2.88e17` RL FLOPs, total ledger `~2.990–2.996e18` FLOPs) lowered the 3-seed official validation score below both the matched `cut10` no-RL control (`41.01%`) and the full-base W42 `stack512` 6-seed reference (`42.80%`): `mix` **39.44%** (`-1.57 pp` vs ctrl), `math` **38.95%** (`-2.06 pp`), and `code` **38.60%** (`-2.41 pp`). Because no arm cleared the pre-registered `>= +2.00 pp` gate over `ctrl` at `final`, the conditional `cut20` extension was automatically cancelled by `w55-gate`.

**Secondary finding (validation-selected peak):** The dose curve revealed a sharp inverted-U response on `code`-only RL. At `20pct` (`step 800`, `~39.2M` code tokens, `~5.83e16` RL FLOPs, total `2.766e18` FLOPs), `cut10/code` scored **44.41%** (`47.38% / 42.52% / 43.34%`, **+3.40 pp** vs matched `ctrl`, item 95% CI `[+1.50, +5.31]`, seed 95% CI `[-1.42, +8.22]`; **+1.61 pp** vs W42 6-seed `42.80%`, item CI `[-0.25, +3.50]`), driven by Arithmetic (`+9.17 pp` to `64.00%`) and GSM8K Easy (`+5.44 pp` to `39.68%`). Additional `code` RL tokens (`40pct–final`) monotonically erased those gains. Notice this `20pct` peak is validation-selected over 5 dose readouts (`seed CI` crosses `0` over 3 seeds) and leaves `~2.33e17` FLOPs unused; `mix` (`40.14%`) and `math` (`40.32%`) did not exceed `ctrl` at `20pct`.

## Design

W38 built shortened W2 `d14` bases with exact 25% cooldowns (`cut10`: 4,263 updates; `cut20`: 3,789 updates). Spending the freed compute on extra SFT or multi-parent SFT soups did not beat the full-base `split2` soup (47.76%), and prior in-budget RL was capped at <= 5M tokens. W55 tests whether reallocating ~10% of pretraining compute (`cut10`, ~2.83e17 FLOPs freed; ~2.92e17 FLOPs total RL headroom after SFT) to a much larger RL dose (~188M tokens, ~37x the W25 dose) improves downstream validation accuracy.

- **Seeds:** 1, 2, and 42 per arm.
- **Shared SFT start (matched no-RL control):** Each seed trains once from the frozen W38 `cut10` base through the strict W27/W38 deterministic `stack512` parent (`512` positions, batch `192`, microbatch `12`, `1,416` updates on a `2,220` horizon, `init_lr_frac=0.8`, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, whole-row selection + W36 boundary isolation) and the W34 tail (`192` positions, batch `512`, microbatch `32`, `25` updates on a `150` horizon, `init_lr_frac=0.4`, `gsm8k:16,mbpp:8,tinygsm:0.125`). The evaluated `sft:tail:25` checkpoint is Arm 4 (the matched no-RL control), and Arms 1–3 branch directly from that exact checkpoint to isolate the RL effect from SFT variance.
- **RL arms (stock `scripts.chat_rl` on fixed `prepare_data --rl` splits):**
  1. `mix`: 1:1 math+code (`--math-tokens 94000000 --code-tokens 94000000`, 188M total).
  2. `math`: math-only (`--math-tokens 188000000 --code-tokens 0`, 188M total).
  3. `code`: code-only (`--math-tokens 0 --code-tokens 188000000`, 188M total).
  4. **Matched controls:** `cut10 + stack512(1416) + tail 25` without RL (trained and evaluated here, as neither W38 nor W41b evaluated single-lineage seeds 1/2/42 of this exact configuration) and the full-base W42 `stack512` single-lineage reference (**42.80%** over 6 seeds `1, 2, 42, 3, 4, 5`, SD 2.64 pp; **43.39%** on seeds `1, 2, 42`, SD 3.69 pp).
- **Dose curve:** `chat_rl` saves every `200` updates on `cut10` (`400` on `cut20`). After verifying every checkpoint ledger against the strict `3e18` cap, the runner selects and evaluates the checkpoints nearest **20%, 40%, 60%, 80%, and 100% (final)** of the requested RL token budget using the unchanged official evaluator (`w5-capture.py`).
- **Dependent gate to `cut20`:** After `cut10` completes, `w55-gate` checks whether any of Arms 1–3 achieves `>= +2.00 pp` over the matched `cut10` no-RL control (`ctrl`) at the final checkpoint (3-seed mean). Only if the gate passes do `cut20-sft` and `cut20-rl` (372M RL tokens: `186M+186M` mix, `372M` math, `372M` code) execute; otherwise `cut20` is cancelled/skipped.

## Strict compute ledgers (`<= 3e18` exact)

`d14` `estimate_flops()` is `1,139,543,640` FLOPs per training position. Pretraining charges `524,288` positions/update (`597,449,055,928,320` FLOPs/update). SFT charges `98,304` positions/update (`112,021,697,986,560` FLOPs/update; `1,416 + 25 = 1,441` updates = `161,423,266,798,632,960` FLOPs). `scripts.plan_budget` prices RL at `1.35 * estimate_flops()` (`1,538,383,914` FLOPs/token); measured `chat_rl` ledgers in W14/W25b run ~`1.30–1.315 * estimate_flops()` (~`2.80e17` FLOPs for `188M` tokens), leaving extra headroom for the final-step boundary.

| Base | Arm | Math RL tokens | Code RL tokens | Pretraining FLOPs | SFT FLOPs | Planned C_RL (`1.35x`) | Planned Total FLOPs | Headroom vs `3e18` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cut10` | `ctrl` | 0 | 0 | 2,546,925,325,422,428,160 | 161,423,266,798,632,960 | 0 | 2,708,348,592,221,061,120 | 291,651,407,778,938,880 |
| `cut10` | `mix` | 94,000,000 | 94,000,000 | 2,546,925,325,422,428,160 | 161,423,266,798,632,960 | 289,216,175,832,000,064 | 2,997,564,768,053,061,120 | 2,435,231,946,938,880 |
| `cut10` | `math` | 188,000,000 | 0 | 2,546,925,325,422,428,160 | 161,423,266,798,632,960 | 289,216,175,832,000,064 | 2,997,564,768,053,061,120 | 2,435,231,946,938,880 |
| `cut10` | `code` | 0 | 188,000,000 | 2,546,925,325,422,428,160 | 161,423,266,798,632,960 | 289,216,175,832,000,064 | 2,997,564,768,053,061,120 | 2,435,231,946,938,880 |
| `cut20` (gated) | `ctrl` | 0 | 0 | 2,263,734,472,912,404,480 | 161,423,266,798,632,960 | 0 | 2,425,157,739,711,037,440 | 574,842,260,288,962,560 |
| `cut20` (gated) | `mix` | 186,000,000 | 186,000,000 | 2,263,734,472,912,404,480 | 161,423,266,798,632,960 | 572,278,816,008,000,064 | 2,997,436,555,719,037,440 | 2,563,444,280,962,560 |
| `cut20` (gated) | `math` | 372,000,000 | 0 | 2,263,734,472,912,404,480 | 161,423,266,798,632,960 | 572,278,816,008,000,064 | 2,997,436,555,719,037,440 | 2,563,444,280,962,560 |
| `cut20` (gated) | `code` | 0 | 372,000,000 | 2,263,734,472,912,404,480 | 161,423,266,798,632,960 | 572,278,816,008,000,064 | 2,997,436,555,719,037,440 | 2,563,444,280,962,560 |

## Provenance and Kuma jobs

- **Scratch root:** `/scratch/bche/cs433-rl-cut-0d48585-w55`
- **Checkpoint archive:** `/scratch/bche/results/checkpoints/rl/rl-cut/` (`48` scored checkpoint directories: 3 `ctrl` + 45 RL dose points, each hard-linked with `SHA256SUMS`)
- **Frozen inputs:**
  - `cut10` base: `/scratch/bche/cs433-sft-redesign-e4c296a-w38/pretrain/cut10/nanochat/base_checkpoints/cut10/model_004263.pt` (`sha256: 9b8378ecbf74e674e764205cf3929fc7b677383475d5cd5b8b2153f2433dfbd9`)
  - `cut20` base: `/scratch/bche/cs433-sft-redesign-e4c296a-w38/pretrain/cut20/nanochat/base_checkpoints/cut20/model_003789.pt` (`sha256: d54be2adb19315246007c0a089163fc295f151e6eb2eb4d977670911eb059036`)
  - RL problem splits: `/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl` (verified against `PROBLEM_SOURCES` and `rl_exclude.json`)
  - W42 `stack512` 6-seed reference: `/scratch/bche/cs433-stack512-confirm-w42-bfcd01` (**42.80%** over seeds `1, 2, 42, 3, 4, 5`, SD 2.64 pp; **43.39%** over seeds `1, 2, 42`, SD 3.69 pp)

| Slot | Job ID | Scope | Array / Dependency | Elapsed / Walltime | Final state |
|---|---|---|---|---:|---|
| `cut10-sft` | `5264662` (`_0..2`) | `cut10` strict `stack512` + `tail 25` + matched `ctrl` eval (seeds 1, 2, 42) | `0-2%6` | 40m–41m / 01:30:00 | `COMPLETED 0:0` (`kl013, kl017, kl016`) |
| `cut10-rl` (s1, s2) | `5264665` (`_0..5`) | `cut10` RL (`mix`, `math`, `code` × seeds 1, 2) + 5-point eval | `0-8%6`, `afterok:5264662` | 4h35m–9h10m / 24:00:00 | `COMPLETED 0:0` (`kl002, kl003, kl005, kl006, kl017`) |
| `cut10-rl` (s42, superseded) | `5264665` (`_6..8`) | `cut10` RL seed 42 initial dispatch (failed preflight `source.sha256` after runner patch) | `6-8` | 00:00:00 / 24:00:00 | `FAILED 1:0` (superseded by `5272314`) |
| `cut10-rl-s42` | `5272314` (`_6..8`) | `cut10` RL (`mix`, `math`, `code` × seed 42) + 5-point eval | `6-8%6` | 4h36m–9h54m / 24:00:00 | `COMPLETED 0:0` (`kl008, kl006, kl009`) |
| `gate` (superseded) | `5264667` | Initial gate placeholder before `5272314` resubmission | `afterok:5264665` | — | `CANCELLED` |
| `cut20-sft` / `cut20-rl` (superseded) | `5264669`, `5264671` | Initial `cut20` placeholders before `5272314` resubmission | `afterok:5264667` | — | `CANCELLED` |
| `gate` | `5272315` | Evaluate `>= +2.00 pp` over matched `cut10` `ctrl` at `final`; cancel `cut20` if failed | `afterok:5264665_{0,2,3,5},5272314` | 00:01:30 / 00:05:00 | `COMPLETED 0:0` (`kl001`, `passed: false`) |
| `cut20-sft` / `cut20-rl` | `5272316`, `5272317` | Conditional `cut20` strict SFT + 372M-token RL | `afterok:5272315` | — | `CANCELLED` by gate (`5272315`) |

## Official results: `cut10 -> cut20` gate

Gate verdict in `/scratch/bche/cs433-rl-cut-0d48585-w55/gate.json`: **NOT PASSED (`passed: false`; `cut20` skipped)**.

- Matched `cut10` `ctrl` (`sft:tail:25`) 3-seed mean: **41.01%** (`44.04% / 41.02% / 37.96%`).
- `cut10/mix` at `final`: **39.44%** (`38.70% / 41.03% / 38.59%`), **−1.57 pp** vs `ctrl` (item CI `[-3.72, +0.58]`, seed CI `[-9.73, +6.59]`).
- `cut10/math` at `final`: **38.95%** (`40.24% / 39.09% / 37.52%`), **−2.06 pp** vs `ctrl` (item CI `[-4.32, +0.12]`, seed CI `[-6.25, +2.13]`).
- `cut10/code` at `final`: **38.60%** (`37.44% / 40.19% / 38.17%`), **−2.41 pp** vs `ctrl` (item CI `[-4.61, -0.20]`, seed CI `[-11.53, +6.71]`).

## Paired 3-seed dose-curve summaries (`cut10`)

Full-base W42 `stack512` single-lineage reference: **42.80%** (6 seeds, SD 2.64 pp) | **43.39%** (seeds 1/2/42, SD 3.69 pp).

| Base | Arm | Readout | Official mean | Arith | GSM8K | PyMath | MBPP | Seeds (1 / 2 / 42) | Δ vs matched ctrl (pp) | Ctrl item 95% CI | Ctrl seed 95% CI | Δ vs W42 6-seed (pp) | W42 6-seed item CI |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|---|
| cut10 | ctrl | start | 41.01% | 54.83% | 34.24% | 69.83% | 5.13% | 44.04% / 41.02% / 37.96% | — | — | — | -1.79 | [-3.76, +0.20] |
| cut10 | mix | 20pct | 40.14% | 48.17% | 38.55% | 68.33% | 5.49% | 43.55% / 40.61% / 36.25% | -0.87 | [-2.81, +1.04] | [-2.69, +0.94] | -2.66 | [-4.63, -0.67] |
| cut10 | mix | 40pct | 38.77% | 55.00% | 37.87% | 59.67% | 2.56% | 39.22% / 39.03% / 38.08% | -2.23 | [-4.39, -0.11] | [-8.39, +3.92] | -4.02 | [-6.00, -2.01] |
| cut10 | mix | 60pct | 39.03% | 49.67% | 41.04% | 59.17% | 6.23% | 36.89% / 39.95% / 40.24% | -1.98 | [-4.21, +0.22] | [-13.85, +9.89] | -3.77 | [-5.84, -1.67] |
| cut10 | mix | 80pct | 38.84% | 47.50% | 41.95% | 61.17% | 4.76% | 36.80% / 40.11% / 39.62% | -2.16 | [-4.31, +0.02] | [-13.54, +9.21] | -3.95 | [-5.91, -1.96] |
| cut10 | mix | final | 39.44% | 48.17% | 42.63% | 61.83% | 5.13% | 38.70% / 41.03% / 38.59% | -1.57 | [-3.72, +0.58] | [-9.73, +6.59] | -3.36 | [-5.38, -1.33] |
| cut10 | math | 20pct | 40.32% | 50.83% | 40.82% | 66.33% | 3.30% | 41.65% / 40.22% / 39.08% | -0.69 | [-2.55, +1.15] | [-5.06, +3.68] | -2.48 | [-4.42, -0.55] |
| cut10 | math | 40pct | 38.97% | 54.83% | 41.72% | 57.50% | 1.83% | 37.34% / 39.39% / 40.18% | -2.04 | [-4.22, +0.13] | [-13.15, +9.08] | -3.83 | [-5.81, -1.86] |
| cut10 | math | 60pct | 38.50% | 49.17% | 43.76% | 58.50% | 2.56% | 38.17% / 38.66% / 38.66% | -2.51 | [-4.69, -0.33] | [-10.68, +5.66] | -4.30 | [-6.26, -2.37] |
| cut10 | math | 80pct | 38.59% | 46.83% | 45.58% | 60.50% | 1.47% | 39.54% / 40.10% / 36.14% | -2.41 | [-4.63, -0.23] | [-7.04, +2.21] | -4.20 | [-6.11, -2.31] |
| cut10 | math | final | 38.95% | 48.17% | 45.80% | 60.00% | 1.83% | 40.24% / 39.09% / 37.52% | -2.06 | [-4.32, +0.12] | [-6.25, +2.13] | -3.85 | [-5.74, -1.94] |
| cut10 | code | 20pct | **44.41%** | 64.00% | 39.68% | 70.67% | 3.30% | 47.38% / 42.52% / 43.34% | **+3.40** | [+1.50, +5.31] | [-1.42, +8.22] | +1.61 | [-0.25, +3.50] |
| cut10 | code | 40pct | 40.70% | 56.67% | 37.19% | 66.00% | 2.93% | 44.15% / 42.15% / 35.79% | -0.31 | [-2.50, +1.90] | [-4.50, +3.88] | -2.10 | [-4.00, -0.22] |
| cut10 | code | 60pct | 39.38% | 56.67% | 34.69% | 60.67% | 5.49% | 38.87% / 40.11% / 39.16% | -1.63 | [-3.83, +0.59] | [-9.69, +6.43] | -3.42 | [-5.48, -1.31] |
| cut10 | code | 80pct | 38.53% | 52.83% | 33.56% | 61.50% | 6.23% | 37.49% / 40.48% / 37.62% | -2.48 | [-4.79, -0.14] | [-11.24, +6.29] | -4.27 | [-6.44, -2.07] |
| cut10 | code | final | 38.60% | 54.50% | 33.11% | 61.67% | 5.13% | 37.44% / 40.19% / 38.17% | -2.41 | [-4.61, -0.20] | [-11.53, +6.71] | -4.20 | [-6.24, -2.12] |

## Validation-selected peaks

- `cut10/mix`: **40.14%** at `20pct` (5/5 dose points complete; `-0.87 pp` vs ctrl).
- `cut10/math`: **40.32%** at `20pct` (5/5 dose points complete; `-0.69 pp` vs ctrl).
- `cut10/code`: **44.41%** at `20pct` (5/5 dose points complete; `+3.40 pp` vs ctrl).

## Mechanism and failure-mode observations

1. **Subset trade-offs under high-dose RL:** `math`-only and `mix` RL pushed GSM8K Easy steadily upward (`34.24% -> 45.80%`, `+11.56 pp` on `math final`; `42.63%`, `+8.39 pp` on `mix final`), while steadily eroding Python Math (`69.83% -> 60.00%` on `math final`, `61.83%` on `mix final`), Arithmetic (`54.83% -> 48.17%`), and MBPP Easy (`5.13% -> 1.83%` on `math final`).
2. **Mid-run reward dip on math/mix:** Training logs on `math` and `mix` exhibited a transient reward drop around ~45–60M tokens (e.g., `math-s1` around step 931–961, `mix-s1` around step 980–1023, and the same pattern in `s2` and `s42`) before partial recovery; validation accuracy never recovered to `ctrl`.
3. **Why `code` peaked early (`20pct`) then decayed:** Around `~39.2M` code tokens (`step 800`, total `~2.766e18` FLOPs), `code` RL improved all three seeds on Arithmetic (`+9.17 pp` mean, `189/200`, `185/200`, `174/200` calculator calls vs `177`, `172`, `127` on `ctrl`) and GSM8K Easy (`+5.44 pp`) without losing Python Math (`70.67%`). Beyond `~75M` tokens (`40pct–final`), GSM8K Easy fell back to `33.11%` (`-1.13 pp` vs `ctrl`) and Python Math dropped to `61.67%` (`-8.16 pp`), while MBPP Easy rose only transiently to `6.23%` at `80pct` (`5.13%` at `final`).

## Per-checkpoint dose curve and strict FLOP ledgers

Audited **168** saved RL checkpoints across all 9 runs; every ledger is strictly `<= 3,000,000,000,000,000,000` FLOPs (largest eligible ledger: **2,996,382,326,508,283,904 FLOPs** at `cut10-math-s42` step `3677`; zero runs over budget).

| Base | Arm | Seed | Readout | Step | Math tok | Code tok | C_RL | Total FLOPs | FLOPs/tok | Official | Arith | GSM8K | PyMath | MBPP | Calc items |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cut10 | ctrl | 1 | start (0%) | sft:25 | 0 | 0 | 0 | 2708348592221061120 | — | 44.04% | 60.50% | 38.78% | 72.50% | 4.40% | 177/200 |
| cut10 | ctrl | 2 | start (0%) | sft:25 | 0 | 0 | 0 | 2708348592221061120 | — | 41.02% | 53.00% | 31.29% | 71.00% | 8.79% | 172/200 |
| cut10 | ctrl | 42 | start (0%) | sft:25 | 0 | 0 | 0 | 2708348592221061120 | — | 37.96% | 51.00% | 32.65% | 66.00% | 2.20% | 127/200 |
| cut10 | mix | 1 | 20pct | 800 | 18978919 | 19000015 | 5.723e+16 | 2765578405598936576 | 1.507e+09 | 43.55% | 56.50% | 38.10% | 73.00% | 6.59% | 174/200 |
| cut10 | mix | 1 | 40pct | 1400 | 38016593 | 37977189 | 1.152e+17 | 2823515832538032128 | 1.515e+09 | 39.22% | 47.50% | 45.58% | 60.50% | 3.30% | 186/200 |
| cut10 | mix | 1 | 60pct | 2000 | 54236102 | 54216232 | 1.651e+17 | 2873453985662991360 | 1.522e+09 | 36.89% | 40.00% | 42.18% | 61.00% | 4.40% | 175/200 |
| cut10 | mix | 1 | 80pct | 2800 | 74924344 | 74916310 | 2.283e+17 | 2936615095235147776 | 1.523e+09 | 36.80% | 39.50% | 40.82% | 62.50% | 4.40% | 173/200 |
| cut10 | mix | 1 | final | 3592 | 94010475 | 94042690 | 2.868e+17 | 2995145391157954048 | 1.525e+09 | 38.70% | 42.00% | 44.90% | 63.50% | 4.40% | 174/200 |
| cut10 | mix | 2 | 20pct | 800 | 18998193 | 19022303 | 5.711e+16 | 2765453749606816256 | 1.502e+09 | 40.61% | 50.00% | 39.46% | 67.50% | 5.49% | 172/200 |
| cut10 | mix | 2 | 40pct | 1400 | 37804537 | 37843296 | 1.139e+17 | 2822218427656126464 | 1.505e+09 | 39.03% | 61.50% | 34.01% | 59.50% | 1.10% | 162/200 |
| cut10 | mix | 2 | 60pct | 2000 | 54972003 | 54961753 | 1.664e+17 | 2874715928301682176 | 1.513e+09 | 39.95% | 53.50% | 38.10% | 60.50% | 7.69% | 149/200 |
| cut10 | mix | 2 | 80pct | 2800 | 76243640 | 76232563 | 2.312e+17 | 2939503947591339008 | 1.516e+09 | 40.11% | 54.50% | 39.46% | 61.00% | 5.49% | 152/200 |
| cut10 | mix | 2 | final | 3478 | 94024102 | 94000400 | 2.852e+17 | 2993587001245425152 | 1.517e+09 | 41.03% | 57.00% | 40.14% | 61.50% | 5.49% | 158/200 |
| cut10 | mix | 42 | 20pct | 800 | 19064943 | 19100843 | 5.737e+16 | 2765715146526745600 | 1.503e+09 | 36.25% | 38.00% | 38.10% | 64.50% | 4.40% | 84/200 |
| cut10 | mix | 42 | 40pct | 1400 | 37003411 | 37067535 | 1.117e+17 | 2820033285718768640 | 1.508e+09 | 38.08% | 56.00% | 34.01% | 59.00% | 3.30% | 176/200 |
| cut10 | mix | 42 | 60pct | 2000 | 54313924 | 54340641 | 1.648e+17 | 2873191986995089408 | 1.517e+09 | 40.24% | 55.50% | 42.86% | 56.00% | 6.59% | 139/200 |
| cut10 | mix | 42 | 80pct | 2800 | 75432671 | 75422176 | 2.293e+17 | 2937659925099452416 | 1.520e+09 | 39.62% | 48.50% | 45.58% | 60.00% | 4.40% | 121/200 |
| cut10 | mix | 42 | final | 3509 | 94054110 | 94027866 | 2.860e+17 | 2994330104575857664 | 1.521e+09 | 38.59% | 45.50% | 42.86% | 60.50% | 5.49% | 115/200 |
| cut10 | math | 1 | 20pct | 800 | 36924232 | 0 | 5.592e+16 | 2764271258322628096 | 1.515e+09 | 41.65% | 51.50% | 44.22% | 66.50% | 4.40% | 172/200 |
| cut10 | math | 1 | 40pct | 1400 | 75710721 | 0 | 1.151e+17 | 2823443226443610112 | 1.520e+09 | 37.34% | 41.00% | 45.58% | 59.50% | 3.30% | 181/200 |
| cut10 | math | 1 | 60pct | 2200 | 115992699 | 0 | 1.776e+17 | 2885985179125108224 | 1.531e+09 | 38.17% | 44.00% | 44.90% | 60.50% | 3.30% | 174/200 |
| cut10 | math | 1 | 80pct | 3000 | 151824454 | 0 | 2.325e+17 | 2940898134389841920 | 1.532e+09 | 39.54% | 43.00% | 48.98% | 64.00% | 2.20% | 165/200 |
| cut10 | math | 1 | final | 3823 | 188015038 | 0 | 2.874e+17 | 2995739490883865600 | 1.529e+09 | 40.24% | 45.00% | 49.66% | 63.00% | 3.30% | 170/200 |
| cut10 | math | 2 | 20pct | 800 | 36908172 | 0 | 5.568e+16 | 2764027253444197376 | 1.509e+09 | 40.22% | 53.00% | 38.10% | 66.50% | 3.30% | 176/200 |
| cut10 | math | 2 | 40pct | 1400 | 77833628 | 0 | 1.170e+17 | 2825366569491704832 | 1.503e+09 | 39.39% | 61.00% | 39.46% | 56.00% | 1.10% | 166/200 |
| cut10 | math | 2 | 60pct | 2000 | 109138044 | 0 | 1.656e+17 | 2873963895527585792 | 1.517e+09 | 38.66% | 56.50% | 40.14% | 58.00% | 0.00% | 157/200 |
| cut10 | math | 2 | 80pct | 2800 | 148556214 | 0 | 2.266e+17 | 2934957008109585408 | 1.525e+09 | 40.10% | 55.50% | 44.90% | 60.00% | 0.00% | 155/200 |
| cut10 | math | 2 | final | 3689 | 188007480 | 0 | 2.872e+17 | 2995546131967683072 | 1.528e+09 | 39.09% | 55.00% | 42.86% | 58.50% | 0.00% | 153/200 |
| cut10 | math | 42 | 20pct | 800 | 36828973 | 0 | 5.553e+16 | 2763880658677572096 | 1.508e+09 | 39.08% | 48.00% | 40.14% | 66.00% | 2.20% | 117/200 |
| cut10 | math | 42 | 40pct | 1400 | 73377303 | 0 | 1.108e+17 | 2819187954622702080 | 1.511e+09 | 40.18% | 62.50% | 40.14% | 57.00% | 1.10% | 168/200 |
| cut10 | math | 42 | 60pct | 2200 | 115857014 | 0 | 1.768e+17 | 2885108376002759680 | 1.526e+09 | 38.66% | 47.00% | 46.26% | 57.00% | 4.40% | 114/200 |
| cut10 | math | 42 | 80pct | 3000 | 155121057 | 0 | 2.373e+17 | 2945694845861224448 | 1.530e+09 | 36.14% | 42.00% | 42.86% | 57.50% | 2.20% | 112/200 |
| cut10 | math | 42 | final | 3677 | 188030750 | 0 | 2.880e+17 | 2996382326508283904 | 1.532e+09 | 37.52% | 44.50% | 44.90% | 58.50% | 2.20% | 110/200 |
| cut10 | code | 1 | 20pct | 800 | 0 | 38934436 | 5.803e+16 | 2766382417171375616 | 1.491e+09 | 47.38% | 65.50% | 44.22% | 76.50% | 3.30% | 189/200 |
| cut10 | code | 1 | 40pct | 1600 | 0 | 77909353 | 1.162e+17 | 2824519154176655360 | 1.491e+09 | 44.15% | 60.00% | 44.90% | 69.50% | 2.20% | 193/200 |
| cut10 | code | 1 | 60pct | 2200 | 0 | 113849471 | 1.709e+17 | 2879280911212628992 | 1.501e+09 | 38.87% | 52.00% | 38.10% | 61.00% | 4.40% | 198/200 |
| cut10 | code | 1 | 80pct | 3000 | 0 | 155509549 | 2.334e+17 | 2941793633545060352 | 1.501e+09 | 37.49% | 46.00% | 35.37% | 62.00% | 6.59% | 195/200 |
| cut10 | code | 1 | final | 3630 | 0 | 188014329 | 2.819e+17 | 2990212202643882496 | 1.499e+09 | 37.44% | 49.50% | 32.65% | 61.00% | 6.59% | 193/200 |
| cut10 | code | 2 | 20pct | 800 | 0 | 39258305 | 5.839e+16 | 2766740653143840768 | 1.487e+09 | 42.52% | 59.00% | 38.78% | 69.00% | 3.30% | 185/200 |
| cut10 | code | 2 | 40pct | 1400 | 0 | 72678304 | 1.088e+17 | 2817197127955554304 | 1.498e+09 | 42.15% | 62.00% | 34.69% | 67.50% | 4.40% | 188/200 |
| cut10 | code | 2 | 60pct | 2200 | 0 | 116721919 | 1.752e+17 | 2883526102535350272 | 1.501e+09 | 40.11% | 58.00% | 33.33% | 62.50% | 6.59% | 169/200 |
| cut10 | code | 2 | 80pct | 2800 | 0 | 148546401 | 2.227e+17 | 2931006076386802176 | 1.499e+09 | 40.48% | 55.00% | 37.41% | 64.00% | 5.49% | 163/200 |
| cut10 | code | 2 | final | 3549 | 0 | 188031658 | 2.814e+17 | 2989723583602987520 | 1.496e+09 | 40.19% | 55.50% | 35.37% | 65.50% | 4.40% | 168/200 |
| cut10 | code | 42 | 20pct | 800 | 0 | 39308980 | 5.850e+16 | 2766843798234490368 | 1.488e+09 | 43.34% | 67.50% | 36.05% | 66.50% | 3.30% | 174/200 |
| cut10 | code | 42 | 40pct | 1600 | 0 | 79616379 | 1.188e+17 | 2827130072699113472 | 1.492e+09 | 35.79% | 48.00% | 31.97% | 61.00% | 2.20% | 178/200 |
| cut10 | code | 42 | 60pct | 2200 | 0 | 113458666 | 1.705e+17 | 2878822326647194112 | 1.503e+09 | 39.16% | 60.00% | 32.65% | 58.50% | 5.49% | 191/200 |
| cut10 | code | 42 | 80pct | 2800 | 0 | 145403390 | 2.184e+17 | 2926708622889852416 | 1.502e+09 | 37.62% | 57.50% | 27.89% | 58.50% | 6.59% | 183/200 |
| cut10 | code | 42 | final | 3607 | 0 | 188022286 | 2.820e+17 | 2990307442207696896 | 1.500e+09 | 38.17% | 58.50% | 31.29% | 58.50% | 4.40% | 183/200 |

## Archived checkpoints (selected key SHA-256 digests)

All 48 scored checkpoint directories (3 `ctrl` + 45 RL dose readouts) are hard-linked with per-directory `SHA256SUMS` under `/scratch/bche/results/checkpoints/rl/rl-cut/`.

| Archive directory | Checkpoint file | Model SHA-256 |
|---|---|---|
| `cut10-ctrl-s1-t25` | `model_000025.pt` | `f48a83de8bce1d71e2182928638b588f140cb37248d1a03a001af21e22d3d340` |
| `cut10-ctrl-s2-t25` | `model_000025.pt` | `a6876e745784c1b417af296776ea0c0558e8d450ee240c0efa6f1f156ca0e3f7` |
| `cut10-ctrl-s42-t25` | `model_000025.pt` | `e9faa1b145c185b69d0a8f916bd15b1e2eb92b2b842454176124a6b96ae580b` |
| `cut10-code-s1-20pct-step800` | `model_000800.pt` | `a2f72fb3436aea6ab5999ded3e00031dc0def163adc7aa1aa4e582659ee2136d` |
| `cut10-code-s2-20pct-step800` | `model_000800.pt` | `ae0216dabaf7064e4cfc1e1297dfebf84df45960f90df37bd6e7e28fbe9943ce` |
| `cut10-code-s42-20pct-step800` | `model_000800.pt` | `cd7b721f292187348438eb8e48feaad18bd23ca1bb38a429d11055304c25a72b` |
| `cut10-mix-s1-final-step3592` | `model_003592.pt` | `fe1b2eaa3c97330da6bc79484943d0165a92382009f7cbad277562783ff0e5e5` |
| `cut10-mix-s2-final-step3478` | `model_003478.pt` | `e3c98443305a524a4296de0b12e13b8f14cbcd3d3ae56a85908b823b3291cc41` |
| `cut10-mix-s42-final-step3509` | `model_003509.pt` | `d31f7c4bdbd762ba19f58f0c000e4eb6540654ce1e42120ef36abf1c39e3c967` |
| `cut10-math-s1-final-step3823` | `model_003823.pt` | `8e2f7754ae34262a7bdc66881744e5bcf638dcd9d736327ecd5c53dfccbbf99e` |
| `cut10-math-s2-final-step3689` | `model_003689.pt` | `9a43559b3de09da0820a103cda3d2510e0666213d9b0d457bff1b7725e29723f` |
| `cut10-math-s42-final-step3677` | `model_003677.pt` | `9a98eb8df2c87028cdea08517b83ebd74c572e00a61890b077ef19cd0bd9c101` |
| `cut10-code-s1-final-step3630` | `model_003630.pt` | `23791953295fa0a3c705ca21efd822f21e7cfe34f657ba02260d0075ac1fcbbe` |
| `cut10-code-s2-final-step3549` | `model_003549.pt` | `6521485a111325f63c8e88e3932f497d1630a1863cbc52ff83ee5441bfdbb1fd` |
| `cut10-code-s42-final-step3607` | `model_003607.pt` | `85fd11e07f42f3f7e4348697b26f086c7946d128062600509a9084f4a9816a07` |

## Reproduction and collection

```bash
# Stage runner under $SCRATCH_ROOT/runner, then:
bash "$SCRATCH_ROOT/runner/prepare.sh"
bash "$SCRATCH_ROOT/runner/submit.sh"
ssh kuma 'bash /scratch/bche/cs433-rl-cut-0d48585-w55/runner/collect.sh'
```
