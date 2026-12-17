# W70: RL placement with task mix held fixed (`rl-code-then-soup`)

**Summary (`n = 3` paired replicates, `r01`–`r03`).** Applying code-only RL **before** uniform weight averaging (`rl-code-then-soup`, `2 × 19.5M = 39M` code tokens) achieved **47.89%** overall (SD **1.91 pp**; `r01`: `50.05%`, `r02`: `46.43%`, `r03`: `47.19%`), lifting the matched shortened SFT soup (`no-rl-control`, `43.11%`) by **+4.78 pp** (Δ SD `2.81 pp`, paired item 95% CI `[+3.16, +6.41]`). Across these **`n = 3`** paired seed blocks, **both placement (for code-only RL) and task mix (before averaging) matter**:

- **Placement effect, code mix fixed (`rl-code-then-soup` − `soup-then-rl-code`, `n = 3`):** **−3.98 pp** (Δ SD **2.33 pp**, paired item 95% CI **`[−5.64, −2.34]`**; `47.89%` vs `51.87%`, negative on all 3 replicates: `−2.77`, `−6.67`, `−2.49 pp`). The gap is concentrated in Arithmetic (`−8.00 pp`, item 95% CI `[−10.83, −5.17]`) and Python Math (`−6.17 pp`, item 95% CI `[−9.17, −3.17]`); GSM8K Easy (`+0.45 pp`, `[−3.40, +4.54]`) and MBPP Easy (`−2.20 pp`, `[−5.86, +1.10]`) intervals cross zero and show no supported difference.
- **Task-mix effect, before averaging (`rl-code-then-soup` − `rl-then-soup`, `n = 3`):** **+2.09 pp** (Δ SD **1.18 pp**, paired item 95% CI **`[+0.66, +3.50]`**; `47.89%` vs `45.81%`, positive on all 3 replicates: `+0.85`, `+2.22`, `+3.20 pp`). This gain comes from Arithmetic (`+8.67 pp`, `[+5.83, +11.67]`), partially offset by lower MBPP Easy (`−2.56 pp`, `[−5.13, −0.73]`); GSM8K Easy and Python Math intervals cross zero.
- **Placement effect, mixed task mix fixed (`soup-then-rl-mix` − `rl-then-soup`, existing W53, `n = 3`):** **−0.84 pp** (Δ SD **1.61 pp**, paired item 95% CI **`[−2.61, +0.90]`**; `44.96%` vs `45.81%`; per-rep `−1.10`, `−2.32`, `+0.88 pp`). The overall interval crosses zero, so no overall placement effect is supported under mixed RL (though Arithmetic favored before-averaging and Python Math favored after-averaging on these 3 replicates).
- **2×2 summary (`r01`–`r03`, `n = 3`):** `soup-then-rl-code` **51.87%** (SD `1.90`) > `rl-code-then-soup` **47.89%** (SD `1.91`) > `rl-then-soup` **45.81%** (SD `2.95`) ≈ `soup-then-rl-mix` **44.96%** (SD `3.10`) > `no-rl-control` **43.11%** (SD `4.71`). Note that W53 `soup-then-rl-code` on `r01`–`r03` used `40M` code tokens (`~40.03M` measured) whereas W70 `rl-code-then-soup` and W53 `rl-then-soup` used `39M` total RL tokens (`~39.03M` measured, matching W53's `2.5%` safety margin; W53's 39M `soup-then-rl-code` extension `r04`–`r07` averaged `51.10%`).
- **Scope and `n = 3` caveat:** Sample size is **`n = 3`** paired replicates (`r01`–`r03`). Replicate-level power is limited (with `df = 2`, a paired *t*-interval uses `t_{0.975,2} = 4.303`, yielding wide seed-level CIs: `[−9.78, +1.82]` pp for `rl-code-then-soup − soup-then-rl-code` and `[−0.85, +5.02]` pp for `rl-code-then-soup − rl-then-soup`). The paired item-level bootstrap 95% CIs below match the W53 methodology and quantify validation-item sampling uncertainty for these 3 seed pairs, not generalization to arbitrary new seeds.
- **Strict compute compliance:** All 30 saved per-branch RL checkpoints and all 15 paired merged-soup checkpoints across `r01`–`r03` passed exact-integer auditing with sum strictly `<= 3,000,000,000,000,000,000` FLOPs (zero tolerance; final policies `99.926%–99.930%` of `3e18`).

## Design and strict compute ledger

- **Intervention:** Stock `scripts.chat_rl` with **0 math + 19,500,000 code tokens** per branch (`39,000,000` RL tokens total across the two branches, `--save-every 100`) starting from the frozen, read-only W53 SFT branch tails (`r01`–`r03`, seeds `53101/53102`, `53201/53202`, `53301/53302`), followed by exact FP64 50/50 uniform weight averaging and W53 `w5-capture.py` / `scripts.evaluate` on `data/val` (638 items).
- **Pre-RL shortened soup ledger:** `2,938,105,094,791,495,680` FLOPs (`97.937%` of `3e18`; W2 base `2,830,116,177,932,451,840` + two `457+25` SFT branches `107,988,916,859,043,840`).
- **Planned total (`scripts.plan_budget`, 39M code tokens):** `2,998,102,067,437,495,680` FLOPs (`99.937%` of `3e18`). Every saved RL step is audited with exact integer arithmetic against strict `<= 3,000,000,000,000,000,000` FLOPs (no tolerance).

## Per-replicate results (`rl-code-then-soup`)

| Rep | Seeds | Stage | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | b1 Code RL tok | b2 Code RL tok | Measured ledger (FLOPs) | FLOPs/RL tok | Policy SHA-256 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| r01 | 53101/53102 | final | 50.05% | 90.50% | 40.82% | 64.50% | 4.40% | 19,507,475 | 19,513,259 | 2,997,857,613,264,523,600 | 1,531,301,755 | `f75a2c723a5681a8cb4541eb8fe71adc05ca7ce08f0884bcc36b6c8eb07ed9d6` |
| r01 | 53101/53102 | mid (~19.5M) | 50.50% | 88.50% | 41.50% | 66.50% | 5.49% | — | — | 2,968,390,113,743,903,744 | — | — |
| r02 | 53201/53202 | final | 46.43% | 71.50% | 43.54% | 63.00% | 7.69% | 19,528,199 | 19,511,113 | 2,997,913,178,627,448,456 | 1,531,996,359 | `47225478e6c7f258087aa4157709f6058f3f7cb5bba11e3403f4032fe5987469` |
| r02 | 53201/53202 | mid (~19.5M) | 44.22% | 65.50% | 42.18% | 61.50% | 7.69% | — | — | 2,968,201,631,000,764,928 | — | — |
| r03 | 53301/53302 | final | 47.19% | 79.00% | 46.26% | 58.00% | 5.49% | 19,506,778 | 19,512,650 | 2,997,774,848,074,023,032 | 1,529,231,881 | `01df3373d47f60e33be9a2f55f99f83f837e598d59fcac7b0d6fc93f1a42fe3a` |
| r03 | 53301/53302 | mid (~19.5M) | 45.20% | 76.00% | 40.82% | 58.50% | 5.49% | — | — | 2,968,189,618,301,208,576 | — | — |

## Paired per-replicate table (`r01`–`r03`, overall accuracy)

| Rep | Seeds | `no-rl-control` (W53) | `soup-then-rl-code` (W53) | `rl-code-then-soup` (W70) | Δ Placement (code) | `rl-then-soup` (W53) | Δ Task-mix (before) | `soup-then-rl-mix` (W53) | Δ Placement (mix) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r01 | 53101/53102 | 48.34% | 52.82% | 50.05% | -2.77 pp | 49.21% | +0.85 pp | 48.11% | +1.10 pp |
| r02 | 53201/53202 | 39.20% | 53.10% | 46.43% | -6.67 pp | 44.22% | +2.22 pp | 41.90% | +2.32 pp |
| r03 | 53301/53302 | 41.79% | 49.68% | 47.19% | -2.49 pp | 43.99% | +3.20 pp | 44.87% | -0.88 pp |

## Paired arm comparisons (`n = 3` replicates, `r01`–`r03`)

Paired item-level 95% CIs use 20,000 stratified bootstrap resamples (`np.random.default_rng(433)`) with equal 1/4 subset weight across the 638 validation items, matching the W53 report exactly. `Arm SD` and `Δ SD` are sample SDs (`ddof=1`) across the paired replicates. Note plainly that `n = 3` replicates gives limited replicate-level power; item-level CIs quantify validation-set sampling uncertainty for these 3 seed pairs, not generalization to new seeds.

### Placement effect, code mix fixed (`rl-code-then-soup` − `soup-then-rl-code`) (`r01,r02,r03`, `n = 3`)

| Metric | `rl-code-then-soup` mean (SD pp) | `soup-then-rl-code` mean (SD pp) | Mean Δ (pp) | Δ SD (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---:|---|
| Overall | 47.89% (1.91) | 51.87% (1.90) | -3.98 | 2.33 | [-5.64, -2.34] |
| Arithmetic | 80.33% (9.57) | 88.33% (6.66) | -8.00 | 3.91 | [-10.83, -5.17] |
| GSM8K Easy | 43.54% (2.72) | 43.08% (2.58) | +0.45 | 5.20 | [-3.40, +4.54] |
| Python Math | 61.83% (3.40) | 68.00% (2.65) | -6.17 | 4.07 | [-9.17, -3.17] |
| MBPP Easy | 5.86% (1.68) | 8.06% (4.58) | -2.20 | 2.91 | [-5.86, +1.10] |

Per-replicate overall Δ: r01: -2.77 pp, r02: -6.67 pp, r03: -2.49 pp.

### Task-mix effect, before averaging (`rl-code-then-soup` − `rl-then-soup`) (`r01,r02,r03`, `n = 3`)

| Metric | `rl-code-then-soup` mean (SD pp) | `rl-then-soup` mean (SD pp) | Mean Δ (pp) | Δ SD (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---:|---|
| Overall | 47.89% (1.91) | 45.81% (2.95) | +2.09 | 1.18 | [+0.66, +3.50] |
| Arithmetic | 80.33% (9.57) | 71.67% (12.09) | +8.67 | 2.52 | [+5.83, +11.67] |
| GSM8K Easy | 43.54% (2.72) | 42.63% (2.75) | +0.91 | 3.07 | [-2.72, +4.76] |
| Python Math | 61.83% (3.40) | 60.50% (4.92) | +1.33 | 1.53 | [-1.00, +3.67] |
| MBPP Easy | 5.86% (1.68) | 8.42% (0.63) | -2.56 | 1.27 | [-5.13, -0.73] |

Per-replicate overall Δ: r01: +0.85 pp, r02: +2.22 pp, r03: +3.20 pp.

### Gain over matched shortened SFT soup (`rl-code-then-soup` − `no-rl-control`) (`r01,r02,r03`, `n = 3`)

| Metric | `rl-code-then-soup` mean (SD pp) | `no-rl-control` mean (SD pp) | Mean Δ (pp) | Δ SD (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---:|---|
| Overall | 47.89% (1.91) | 43.11% (4.71) | +4.78 | 2.81 | [+3.16, +6.41] |
| Arithmetic | 80.33% (9.57) | 63.33% (19.53) | +17.00 | 9.99 | [+14.00, +20.17] |
| GSM8K Easy | 43.54% (2.72) | 38.55% (2.39) | +4.99 | 2.39 | [+1.36, +8.84] |
| Python Math | 61.83% (3.40) | 64.33% (0.29) | -2.50 | 3.61 | [-6.17, +1.33] |
| MBPP Easy | 5.86% (1.68) | 6.23% (2.29) | -0.37 | 3.53 | [-2.56, +1.83] |

Per-replicate overall Δ: r01: +1.72 pp, r02: +7.23 pp, r03: +5.40 pp.

### Placement effect, mixed task mix fixed (`soup-then-rl-mix` − `rl-then-soup`, existing W53) (`r01,r02,r03`, `n = 3`)

| Metric | `soup-then-rl-mix` mean (SD pp) | `rl-then-soup` mean (SD pp) | Mean Δ (pp) | Δ SD (pp) | Paired item 95% CI (pp) |
|---|---:|---:|---:|---:|---|
| Overall | 44.96% (3.10) | 45.81% (2.95) | -0.84 | 1.61 | [-2.61, +0.90] |
| Arithmetic | 65.50% (13.11) | 71.67% (12.09) | -6.17 | 1.76 | [-9.50, -2.83] |
| GSM8K Easy | 43.08% (2.08) | 42.63% (2.75) | +0.45 | 4.53 | [-3.17, +4.08] |
| Python Math | 64.67% (1.26) | 60.50% (4.92) | +4.17 | 5.97 | [+1.00, +7.33] |
| MBPP Easy | 6.59% (2.20) | 8.42% (0.63) | -1.83 | 1.68 | [-5.86, +1.83] |

Per-replicate overall Δ: r01: -1.10 pp, r02: -2.32 pp, r03: +0.88 pp.

## Arithmetic calculator call behaviour (`r01`–`r03`; 200 items/rep, 24 neg-sub items/rep)

| Arm | n | Arith Acc | Items called | Total calls | Returned | Acc (called) | Acc (uncalled) | Neg-sub called | Neg-sub Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no-rl-control (W53) | 3 | 63.33% | 365/600 (60.8%) | 426 | 426 | 94.0% | 15.7% | 31/72 | 31.9% |
| soup-then-rl-code (W53) | 3 | 88.33% | 546/600 (91.0%) | 592 | 592 | 94.3% | 27.8% | 59/72 | 75.0% |
| soup-then-rl-mix (W53) | 3 | 65.50% | 404/600 (67.3%) | 449 | 449 | 87.1% | 20.9% | 41/72 | 15.3% |
| rl-then-soup (W53) | 3 | 71.67% | 427/600 (71.2%) | 455 | 455 | 91.8% | 22.0% | 43/72 | 30.6% |
| rl-code-then-soup (W70) | 3 | 80.33% | 491/600 (81.8%) | 554 | 554 | 92.9% | 23.9% | 45/72 | 47.2% |

## Strict `<= 3e18` ledger audit across all saved W70 RL checkpoints

| Rep | Branch | Step | Code tokens | Branch `C_RL` (FLOPs) | Branch total (FLOPs) | `<= 3e18` |
|---:|---|---:|---:|---:|---:|---|
| r01 | b1 | 100 | 4,991,445 | 7,714,792,582,715,896 | 2,891,825,428,944,689,656 | OK |
| r01 | b1 | 200 | 9,865,896 | 15,175,337,174,482,456 | 2,899,285,973,536,456,216 | OK |
| r01 | b1 | 300 | 14,654,073 | 22,476,071,584,673,640 | 2,906,586,707,946,647,400 | OK |
| r01 | b1 | 400 | 19,459,962 | 29,783,721,059,679,680 | 2,913,894,357,421,653,440 | OK |
| r01 | b1 | 401 | 19,507,475 | 29,854,800,275,993,424 | 2,913,965,436,637,967,184 | OK |
| r01 | b2 | 100 | 4,931,138 | 7,641,978,430,360,696 | 2,891,752,614,792,334,456 | OK |
| r01 | b2 | 200 | 9,802,213 | 15,109,681,777,925,400 | 2,899,220,318,139,899,160 | OK |
| r01 | b2 | 300 | 14,594,623 | 22,418,109,290,915,816 | 2,906,528,745,652,889,576 | OK |
| r01 | b2 | 400 | 19,416,859 | 29,752,223,294,280,768 | 2,913,862,859,656,254,528 | OK |
| r01 | b2 | 402 | 19,513,259 | 29,897,718,197,034,496 | 2,914,008,354,559,008,256 | OK |
| r02 | b1 | 100 | 4,934,357 | 7,660,269,412,312,824 | 2,891,770,905,774,286,584 | OK |
| r02 | b1 | 200 | 9,798,257 | 15,119,005,777,643,032 | 2,899,229,642,139,616,792 | OK |
| r02 | b1 | 300 | 14,593,072 | 22,437,420,573,313,256 | 2,906,548,056,935,287,016 | OK |
| r02 | b1 | 400 | 19,429,579 | 29,784,106,814,006,464 | 2,913,894,743,175,980,224 | OK |
| r02 | b1 | 402 | 19,528,199 | 29,932,888,989,943,040 | 2,914,043,525,351,916,800 | OK |
| r02 | b2 | 100 | 4,883,064 | 7,544,321,195,092,984 | 2,891,654,957,557,066,744 | OK |
| r02 | b2 | 200 | 9,728,738 | 14,977,530,431,626,392 | 2,899,088,166,793,600,152 | OK |
| r02 | b2 | 300 | 14,491,438 | 22,240,664,047,328,232 | 2,906,351,300,409,301,992 | OK |
| r02 | b2 | 400 | 19,274,168 | 29,515,377,604,215,488 | 2,913,626,013,966,189,248 | OK |
| r02 | b2 | 405 | 19,511,113 | 29,875,194,846,009,736 | 2,913,985,831,207,983,496 | OK |
| r03 | b1 | 100 | 4,929,534 | 7,603,477,143,882,232 | 2,891,714,113,505,855,992 | OK |
| r03 | b1 | 200 | 9,769,096 | 15,002,021,343,731,608 | 2,899,112,657,705,705,368 | OK |
| r03 | b1 | 300 | 14,525,329 | 22,245,120,907,680,488 | 2,906,355,757,269,654,248 | OK |
| r03 | b1 | 400 | 19,317,748 | 29,515,121,132,155,968 | 2,913,625,757,494,129,728 | OK |
| r03 | b1 | 404 | 19,506,778 | 29,797,662,272,533,336 | 2,913,908,298,634,507,096 | OK |
| r03 | b2 | 100 | 4,968,035 | 7,692,096,605,195,256 | 2,891,802,732,967,169,016 | OK |
| r03 | b2 | 200 | 9,792,063 | 15,082,502,165,981,208 | 2,899,193,138,527,954,968 | OK |
| r03 | b2 | 300 | 14,555,523 | 22,350,531,953,658,984 | 2,906,461,168,315,632,744 | OK |
| r03 | b2 | 400 | 19,365,046 | 29,651,661,022,274,624 | 2,913,762,297,384,248,384 | OK |
| r03 | b2 | 403 | 19,512,650 | 29,872,091,009,994,016 | 2,913,982,727,371,967,776 | OK |

### Merged soup strict ledger audit (both branches' RL FLOPs counted)

| Rep | Steps `(b1, b2)` | Total code tokens | Combined `C_RL` (FLOPs) | Exact total FLOPs | % of `3e18` | `<= 3e18` |
|---:|---|---:|---:|---:|---:|---|
| r01 | (100, 100) | 9,922,583 | 15,356,771,013,076,592 | 2,953,461,865,804,572,272 | 98.449% | OK |
| r01 | (200, 200) | 19,668,109 | 30,285,018,952,407,856 | 2,968,390,113,743,903,536 | 98.946% | OK |
| r01 | (300, 300) | 29,248,696 | 44,894,180,875,589,456 | 2,982,999,275,667,085,136 | 99.433% | OK |
| r01 | (400, 400) | 38,876,821 | 59,535,944,353,960,448 | 2,997,641,039,145,456,128 | 99.921% | OK |
| r01 | (401, 402) | 39,020,734 | 59,752,518,473,027,920 | 2,997,857,613,264,523,600 | 99.929% | OK |
| r02 | (100, 100) | 9,817,421 | 15,204,590,607,405,808 | 2,953,309,685,398,901,488 | 98.444% | OK |
| r02 | (200, 200) | 19,526,995 | 30,096,536,209,269,424 | 2,968,201,631,000,765,104 | 98.940% | OK |
| r02 | (300, 300) | 29,084,510 | 44,678,084,620,641,488 | 2,982,783,179,412,137,168 | 99.426% | OK |
| r02 | (400, 400) | 38,703,747 | 59,299,484,418,221,952 | 2,997,404,579,209,717,632 | 99.913% | OK |
| r02 | (402, 405) | 39,039,312 | 59,808,083,835,952,776 | 2,997,913,178,627,448,456 | 99.930% | OK |
| r03 | (100, 100) | 9,897,569 | 15,295,573,749,077,488 | 2,953,400,668,540,573,168 | 98.447% | OK |
| r03 | (200, 200) | 19,561,159 | 30,084,523,509,712,816 | 2,968,189,618,301,208,496 | 98.940% | OK |
| r03 | (300, 300) | 29,080,852 | 44,595,652,861,339,472 | 2,982,700,747,652,835,152 | 99.423% | OK |
| r03 | (400, 400) | 38,682,794 | 59,166,782,154,430,592 | 2,997,271,876,945,926,272 | 99.909% | OK |
| r03 | (404, 403) | 39,019,428 | 59,669,753,282,527,352 | 2,997,774,848,074,023,032 | 99.926% | OK |

## Kuma provenance & reproducibility

- **Remote root:** `/scratch/bche/cs433-rl-placement-c38b-w70` (`source.sha256` and `inputs.sha256` verified; W53 root `/scratch/bche/cs433-rl-soup-0d48585-w53` untouched and verified read-only).
- **Hard-linked weights archive (`SHA256SUMS` verified for `r01`–`r03`):** `/scratch/bche/results/checkpoints/rl/rl-placement/rl-code-then-soup-r0{1,2,3}/`.
- **Resource cap:** `--qos=academic -p l40s -A cs-433`, max 4 concurrent GPUs at all times.

| Job | Stage | Scope | State | Elapsed | Node | Notes |
|---|---|---|---|---|---|---|
| `5355446` | `b0` | `r01-b1` (seed `53101`, `19.5M` code) | COMPLETED (`0:0`) | `01:22:54` | `kl016` | Step 401 |
| `5355447` | `b1` | `r01-b2` (seed `53102`, `19.5M` code) | COMPLETED (`0:0`) | `01:22:30` | `kl016` | Step 402 |
| `5356673` | `soup1` | `rl-code-then-soup-r01` soup + eval + archive | COMPLETED (`0:0`) | `00:02:43` | `kl019` | Retry after `5355450` (`kl009`, Slurm `0:53` before output) |
| `5355630` | `b2` | `r02-b1` (seed `53201`, `19.5M` code) | COMPLETED (`0:0`) | `01:09:46` | `kl008` | Step 402; retry after `5355448` (`ENOSPC` in triton cache) |
| `5356675` | `b3` | `r02-b2` (seed `53202`, `19.5M` code) | COMPLETED (`0:0`) | `01:13:29` | `kl015` | Step 405; retry after `5355449` (`ENOSPC`) and `5355631` (`kl013` step-300 file open error) |
| `5357794` | `soup2` | `rl-code-then-soup-r02` soup + eval + archive | COMPLETED (`0:0`) | `00:02:41` | `kl016` | Retry after `5356676` (`kl002`, Slurm `0:53`) |
| `5356674` | `b4` | `r03-b1` (seed `53301`, `19.5M` code) | COMPLETED (`0:0`) | `01:09:27` | `kl013` | Step 404 |
| `5357795` | `b5` | `r03-b2` (seed `53302`, `19.5M` code) | COMPLETED (`0:0`) | `01:10:55` | `kl015` | Step 403; retry after `5355453` (`kl002` `ENOSPC` before cache cleanup) |
| `5357796` | `soup3` | `rl-code-then-soup-r03` soup + eval + archive | COMPLETED (`0:0`) | `00:02:06` | `kl012` | Final replicate landed 2026-12-17 01:56 CET |

```bash
ssh kuma 'bash /scratch/bche/cs433-rl-placement-c38b-w70/runner/run.sh collect'
```
