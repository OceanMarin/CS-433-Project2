# W55 large RL budget funded by shorter pretraining

**Pending official results.** All five Slurm jobs in the gated DAG are submitted and validly queued on Kuma (`--qos=academic -p l40s`, throttle `%6`). Every planned ledger is strictly below `3,000,000,000,000,000,000` FLOPs (`<= 3e18`, no 5% tolerance).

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
- **Checkpoint archive:** `/scratch/bche/results/checkpoints/rl/rl-cut/` (hard-linked weights + `SHA256SUMS`)
- **Frozen inputs:**
  - `cut10` base: `/scratch/bche/cs433-sft-redesign-e4c296a-w38/pretrain/cut10/nanochat/base_checkpoints/cut10/model_004263.pt` (`sha256: 9b8378ecbf74e674e764205cf3929fc7b677383475d5cd5b8b2153f2433dfbd9`)
  - `cut20` base: `/scratch/bche/cs433-sft-redesign-e4c296a-w38/pretrain/cut20/nanochat/base_checkpoints/cut20/model_003789.pt` (`sha256: d54be2adb19315246007c0a089163fc295f151e6eb2eb4d977670911eb059036`)
  - RL problem splits: `/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl` (verified against `PROBLEM_SOURCES` and `rl_exclude.json`)
  - W42 `stack512` 6-seed reference: `/scratch/bche/cs433-stack512-confirm-w42-bfcd01` (**42.80%** over seeds `1, 2, 42, 3, 4, 5`; **43.39%** over seeds `1, 2, 42`)

| Slot | Job ID | Scope | Array / Dependency | Walltime | State at submission |
|---|---|---|---|---:|---|
| `cut10-sft` | `5264662` | `cut10` strict `stack512` + `tail 25` + matched `ctrl` eval (seeds 1, 2, 42) | `0-2%6` | 01:30:00 | PENDING (Priority) |
| `cut10-rl` | `5264665` | `cut10` RL (`mix`, `math`, `code` × seeds 1, 2, 42) + 5-point dose curve eval | `0-8%6`, `afterok:5264662` | 24:00:00 | PENDING (Dependency) |
| `gate` | `5264667` | Check `>= +2.00 pp` over matched `cut10` `ctrl` at final; cancel `cut20` if failed | `afterok:5264665` | 00:05:00 | PENDING (Dependency) |
| `cut20-sft` | `5264669` | `cut20` strict `stack512` + `tail 25` + matched `ctrl` eval (conditional on gate) | `0-2%6`, `afterok:5264667` | 01:30:00 | PENDING (Dependency) |
| `cut20-rl` | `5264671` | `cut20` RL (`mix`, `math`, `code` × seeds 1, 2, 42) + 5-point dose curve eval | `0-8%6`, `afterok:5264669` | 48:00:00 | PENDING (Dependency) |

## Pending results

Scores, strict per-checkpoint RL ledgers, dose curves (`20% / 40% / 60% / 80% / final`), paired item/seed 95% CIs, gate outcome, and published SHA-256 digests will be populated once the Kuma jobs finish.

## Reproduction and collection

```bash
# Stage runner under $SCRATCH_ROOT/runner, then:
bash "$SCRATCH_ROOT/runner/prepare.sh"
bash "$SCRATCH_ROOT/runner/submit.sh"
ssh kuma 'bash /scratch/bche/cs433-rl-cut-0d48585-w55/runner/collect.sh'
```
