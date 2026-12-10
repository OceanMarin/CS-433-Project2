# W56 heterogeneous tails in the same-parent soup

**Verdict: all three heterogeneous-tail arms were screened out at the `s1, s2, s42` gate against W50's matched uniform `tails3` control (48.01%).** `hetero-seqlen` scored **48.41%** (**+0.40 pp**, paired item 95% CI `[−0.95, +1.74]`), just below the `+0.50 pp` extension threshold; `hetero-calc-code` scored **47.17%** (**−0.85 pp**, item CI `[−2.29, +0.64]`); and `hetero-magicoder` scored **46.52%** (**−1.50 pp**, item CI `[−2.99, −0.01]`). On per-subset effects, `hetero-magicoder` lifted MBPP Easy by **+3.30 pp** (`4.03% → 7.33%`, item CI `[+1.10, +5.86]`) but dropped on Arithmetic (`−3.00 pp`), GSM8K Easy (`−2.95 pp`), and Python Math (`−3.33 pp`), failing the "without losing overall" condition. No arm triggered the Python Math `< 55%` flag.

## Question and design

W50 showed that uniform `tails3` averaging across three 25-update tails differing only in data order (`192` positions, `gsm8k:16,mbpp:8,tinygsm:0.125`) lifted the seed-123 `stack512-short` score from 45.27% (single tail) to **48.01%** on seeds 1, 2, 42 (`46.88%` across all six seeds 1, 2, 42, 3, 4, 5 after W50 `5263944` completed). W56 asks whether specializing the three tails by data mixture or context length produces a stronger soup at the exact same compute budget (75 tail updates total, **2,997,140,529,630,412,800 FLOPs**).

All arms reuse the frozen `d14-check/d14-20-40-40-s123` base (`42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d`), the frozen W38/W50 `stack512-short` parents (`1,416` updates on a `1,416` horizon, `512` positions, batch `192`, microbatch `12`, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`, init LR frac `0.8`), and the original step-25 standard tail (Tail A, `192` positions, batch `512`, microbatch `32`, `gsm8k:16,mbpp:8,tinygsm:0.125`) read-only:
- Seeds 1, 2, 42: `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38/runs/s123-stack512-short-s{1,2,42}/`
- Seeds 3, 4, 5: `/scratch/bche/cs433-s123-push-d88fbf3-w50/runs/control-s123-s{3,4,5}/`

New tails (`tailB` with data-order seed `1000+s`, `tailC` with `2000+s`) run under the W27/W38 strict deterministic single-L40S adapter (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `math_sdp=True`, `USE_FA3=False`, Torch CPU/CUDA seed 42), 25 updates on a 150-update horizon, `init_lr_frac=0.4`, fresh optimizer, and LRs `0.3 / 0.008 / 0.02`. Each soup averages `[tailA, tailB, tailC]` uniformly (`1/3` each) in `float64` via `runs/weight-averaging/soup.py`'s `average()` helper and is scored on the official 638-item suite.

| Arm | Tail A (reused, seed `s`) | Tail B (order `1000+s`) | Tail C (order `2000+s`) | Positions / update |
|---|---|---|---|---:|
| `tails3` (W50 control) | Standard 192×512 (`gsm8k:16,mbpp:8,tinygsm:0.125`) | Standard 192×512 | Standard 192×512 | 98,304 |
| `hetero-calc-code` | Standard 192×512 | Calculator-heavy 192×512 (`gsm8k:24,mbpp:4,tinygsm:0.125`) | Code-heavy 192×512 (`gsm8k:8,mbpp:16,tinygsm:0.25`) | 98,304 |
| `hetero-magicoder` | Standard 192×512 | Standard 192×512 | Standard + `magicoder:1` at 512×192 (micro 12, W37/W44 8,567 complete rows) | 98,304 |
| `hetero-seqlen` | Standard 192×512 (micro 32) | Standard mix at 256×384 (micro 24) | Standard mix at 384×256 (micro 16) | 98,304 |

### Notes on `hetero-magicoder` and `hetero-seqlen`

- **Magicoder fit census:** CPU preflight scanned all 37,784 rows of the frozen catalog `magicoder` training build (`bd343186f6f0b3fc79b635a5477bd30f25e3c72a57829f75343e7dfcc6eb301d`). Only **41** rows fit completely (`len(ids) <= 193`, ending with `<|assistant_end|>`) at 192 positions (`6,798` tokens, `2,572` assistant targets; `0.026%` of rows at `magicoder:1`), whereas **8,567** rows fit at 512 positions (`W37/W44`'s `selection/512.json`). Following coordinator direction, `hetero-magicoder` tail C trains at **512 positions** (`batch=192`, `device_batch_size=12`, `98,304` positions/update, identical FLOPs) with those exact `8,567` complete Magicoder rows (`magicoder:1`). Tail C in `hetero-magicoder` therefore differs from tails A and B in both sequence length (512 vs 192) and data (`+ magicoder:1`), while `hetero-seqlen` isolates the sequence-length effect without Magicoder.
- **Consumed Magicoder targets in `tailC`:** `116,789 / 1,416,913` (`8.24%`) on seed 1; `119,627 / 1,417,486` (`8.44%`) on seed 2; `106,380 / 1,417,122` (`7.51%`) on seed 42.
- **FLOPs invariance:** `GPT.estimate_flops()` uses `model.config.sequence_len` (`1024`) and yields `1,139,543,640` FLOPs/position across all context lengths. Every tail keeps `max_seq_len * batch_size = 98,304` positions/update and `max_seq_len * device_batch_size = 6,144` positions/microbatch (`16` gradient accumulation steps).

## Screen results (seeds 1, 2, 42)

| Arm | Overall | Seed 95% CI | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Per-seed overall | Δ vs `tails3` (pp) | Paired item CI | Paired seed CI | Python Math <55% |
|---|---:|---|---:|---:|---:|---:|---|---:|---|---|---|
| `tails3` (W50) | 48.01% | [+42.93, +53.09] | 74.17% | 42.86% | 71.00% | 4.03% | 46.36, 47.38, 50.30 | — | — | — | Pass |
| `hetero-calc-code` | 47.17% | [+43.10, +51.23] | 71.17% | 43.31% | 68.33% | 5.86% | 47.79, 45.31, 48.40 | −0.85 | [−2.29, +0.64] | [−5.74, +4.05] | Pass |
| `hetero-magicoder` | 46.52% | [+41.44, +51.59] | 71.17% | 39.91% | 67.67% | 7.33% | 48.77, 44.78, 46.01 | −1.50 | [−2.99, −0.01] | [−10.15, +7.16] | Pass |
| `hetero-seqlen` | 48.41% | [+45.75, +51.07] | 76.67% | 41.95% | 69.17% | 5.86% | 48.31, 47.40, 49.53 | +0.40 | [−0.95, +1.74] | [−3.08, +3.87] | Pass |

*(For reference, W50 `tails3` on the late seeds 3, 4, 5 scored `45.76%` [44.29, 44.76, 48.22; Arithmetic 69.83%, GSM8K Easy 42.63%, Python Math 64.33%, MBPP Easy 6.23%], giving a six-seed `tails3` mean of `46.88%`.)*

### Per-subset paired contrasts vs W50 `tails3` (seeds 1, 2, 42)

| Arm | Subset | Mean (%) | Control (%) | Δ (pp) | Paired item 95% CI | Paired seed 95% CI |
|---|---|---:|---:|---:|---|---|
| `hetero-calc-code` | Arithmetic | 71.17% | 74.17% | −3.00 | [−6.00, −0.00] | [−13.61, +7.61] |
| `hetero-calc-code` | GSM8K Easy | 43.31% | 42.86% | +0.45 | [−2.95, +3.85] | [−4.42, +5.33] |
| `hetero-calc-code` | Python Math | 68.33% | 71.00% | −2.67 | [−5.50, +0.17] | [−18.69, +13.35] |
| `hetero-calc-code` | MBPP Easy | 5.86% | 4.03% | +1.83 | [−0.73, +4.40] | [−6.51, +10.17] |
| `hetero-magicoder` | Arithmetic | 71.17% | 74.17% | −3.00 | [−6.50, +0.33] | [−16.09, +10.09] |
| `hetero-magicoder` | GSM8K Easy | 39.91% | 42.86% | −2.95 | [−6.35, +0.45] | [−9.78, +3.88] |
| `hetero-magicoder` | Python Math | 67.67% | 71.00% | −3.33 | [−5.83, −1.00] | [−19.54, +12.88] |
| `hetero-magicoder` | MBPP Easy | 7.33% | 4.03% | +3.30 | [+1.10, +5.86] | [−1.43, +8.02] |
| `hetero-seqlen` | Arithmetic | 76.67% | 74.17% | +2.50 | [−0.67, +5.50] | [−5.26, +10.26] |
| `hetero-seqlen` | GSM8K Easy | 41.95% | 42.86% | −0.91 | [−4.31, +2.49] | [−3.49, +1.67] |
| `hetero-seqlen` | Python Math | 69.17% | 71.00% | −1.83 | [−4.17, +0.33] | [−12.40, +8.73] |
| `hetero-seqlen` | MBPP Easy | 5.86% | 4.03% | +1.83 | [+0.00, +3.66] | [−1.32, +4.98] |

## Extension gate outcome

Dependent gate `5267223` (`afterok:5267222`) evaluated the prespecified rule (`overall >= +0.5 pp`, or weak subset `>= +3.0 pp` without losing overall):
- **`hetero-calc-code` (SCREENED OUT):** `47.17%` (`−0.85 pp`), max weak-subset delta `+1.83 pp` (MBPP Easy).
- **`hetero-magicoder` (SCREENED OUT):** `46.52%` (`−1.50 pp`), MBPP Easy `+3.30 pp` did not pass because overall fell `−1.50 pp`.
- **`hetero-seqlen` (SCREENED OUT):** `48.41%` (`+0.40 pp`), just short of `+0.50 pp`; max weak-subset delta `+1.83 pp` (MBPP Easy).

## Exact checkpoint ledger

- Base `s123` (4,737 updates): `2,830,116,177,932,451,840` FLOPs
- Shared parent `stack512-short` (1,416 updates): `158,622,724,348,968,960` FLOPs
- Each 25-update tail: `2,800,542,449,664,000` FLOPs (`112,021,697,986,560` per update)
- Three-tail soup (75 tail updates total): **`2,997,140,529,630,412,800` FLOPs** (`<= 3e18` strict cap, exact integer sum)

## Kuma provenance, SHA-256 receipts, and reproduction

- **Scratch root:** `/scratch/bche/cs433-soup-hetero-9796ab9-w56`
- **Screen array:** `5267222_[0-8%6]` (all 9 tasks `COMPLETED`, `0:0`, `00:04:15`–`00:05:25` each)
- **Dependent gate:** `5267223` (`COMPLETED`, `0:0`, `00:00:08`)
- **Control W50 late soups:** `5263944_[0-2]` (`COMPLETED`, `0:0`, `00:04:36`–`00:05:07`)
- **Archive hard-links (`/scratch/bche/results/checkpoints/sft/soup-hetero/`):**
  - `ff54fa7c9b8e3b217757ac21f9fa982e75eb6a353b39fc59287d3faf32946d0b` `hetero-calc-code-s1/model_000000.pt`
  - `b8898d7dce07777478f857e317782d8cc717504a3cbe62a62d650f735baa447f` `hetero-calc-code-s1/meta_000000.json`
  - `382aa9322a7e38d446d3356b4ac811cb9660c2bb868b0d73a6b26c32b89b17eb` `hetero-calc-code-s2/model_000000.pt`
  - `b595af2543c9fcc91b687176faec207ee4bc63220090c651fa2699e15593a01d` `hetero-calc-code-s2/meta_000000.json`
  - `1a94237ef3f7b52b75749da29e1204112f2610b471df89e9efdcfcdaf6d5741d` `hetero-calc-code-s42/model_000000.pt`
  - `e8198e8871936500ca6db243d6728e5ebabbeeebff79bce41d8c88f9ec0469ff` `hetero-calc-code-s42/meta_000000.json`
  - `4e8085f6c261fd0aa570dd58e7e5b0db87d277f5a39a34c935b58acf407217e5` `hetero-magicoder-s1/model_000000.pt`
  - `64feb4de30409775612c935fec86561c77eba5f7079d652d52aa0234176852ce` `hetero-magicoder-s1/meta_000000.json`
  - `09b392130d1cda8ec6d86c7321f1a09a1786b83746110f3c1b70e0789552a87e` `hetero-magicoder-s2/model_000000.pt`
  - `76130300dcc33cc4afe10fd6fb4259ff94748f243e9bb898b2d19b30660c06c7` `hetero-magicoder-s2/meta_000000.json`
  - `ceea9e26be888d2d46cd5340c074babd56e122a0ceb1d6edbb4d959ddbae1eb0` `hetero-magicoder-s42/model_000000.pt`
  - `6b6fa1f62fa2ce004d4a19f449cfeb0d73843a8d8c5a3e9ef88794b985c8aa7a` `hetero-magicoder-s42/meta_000000.json`
  - `31abd135becd24dd5f2800cbeac06f57f7d0dba7275032aad07becc8a600b2b8` `hetero-seqlen-s1/model_000000.pt`
  - `5aaa9f8e1cbadba50203dc483c8164add40053b0e5e9e7f88ad5c04265521307` `hetero-seqlen-s1/meta_000000.json`
  - `7b3ba46f5abb313b573c4dd1bcff0faf034ca638b6f17e309f84cf102853892f` `hetero-seqlen-s2/model_000000.pt`
  - `67bf9e4a7a22a08bf35d75e1a3907948555f1f159a3c6704494b9a5c4b01912c` `hetero-seqlen-s2/meta_000000.json`
  - `560f5877d896fdbd4b0877b9c86f58dab2a7ee26a3c7bf8ea73f0f01e0ea1699` `hetero-seqlen-s42/model_000000.pt`
  - `33810d4a15dc8d82d73ebcee94dc57e0a49a731dc837ce3454a12cb5df00a041` `hetero-seqlen-s42/meta_000000.json`

Reproduce report collection on Kuma:

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-hetero-9796ab9-w56/runner/collect.sh'
```
