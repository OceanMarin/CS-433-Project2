# Weight-Interpolation Curves of Two-Lineage Soups (`runs/soup-interp/`)

## Verdict

1. **Equal weighting ($w = 0.5$) is optimal at the recipe level across all three families.** Every recipe's replicate-mean overall curve peaks strictly at $w = 0.5$:
   - **W41b `split2`** ($n = 3$): **47.76% ± 0.97%** at $w = 0.5$ (`+8.05 pp` over the endpoint mean `39.70%`, `+5.88 pp` over the better endpoint).
   - **W51 `s123-split2`** ($n = 3$): **50.04% ± 1.79%** at $w = 0.5$ (`+5.98 pp` over the endpoint mean `44.05%`, `+5.17 pp` over the better endpoint).
   - **W52 `split2-t50`** ($n = 2$ completed; `r03` not completed on Kuma): **50.19% ± 0.53%** at $w = 0.5$ (`+9.74 pp` over the endpoint mean `40.44%`, `+7.29 pp` over the better endpoint).
2. **In all 8 individual soups, $w = 0.5$ is statistically within noise of the per-soup validation peak.** Per-soup `peak - score(0.5)` ranges from `+0.00 pp` to `+1.01 pp` with paired stratified item SEs of `1.23–1.37 pp`; every 95% item-bootstrap CI spans zero (widest upside `+1.01 pp`, CI `[-1.50, +3.47] pp` on `w52-split2-t50-r02`).
3. **No non-0.5 flag is triggered ($\ge 1\text{ pp}$ above $w=0.5$ in $\ge 2/3$ replicates).** Across all 48 non-0.5 points (6 values of $w$ × 8 soups), only one single point (`w52-split2-t50-r02` at $w = 0.35$, `+1.01 pp`) reaches `>= 1.0 pp` (`0/3` in W41b, `0/3` in W51, `1/2` in W52). Moreover, **selecting $w$ on `data/val` is a validation-selection step and will not be adopted unless it holds consistently across replicates** — which it does not.

---

## Experimental Design & Compute Accounting

- **Interpolation formula**: $W(w) = w A + (1 - w) B$ for $w \in \{0, 0.2, 0.35, 0.5, 0.65, 0.8, 1\}$, computed in `torch.float64` and cast back to checkpoint `dtype` (`bfloat16`), matching [`runs/weight-averaging/soup.py`](../weight-averaging/soup.py). Here $A = \text{ingredients}[0]$ ($w = 1$) and $B = \text{ingredients}[1]$ ($w = 0$) as ordered in each soup's archived `ingredients.json`.
- **Reused vs. newly evaluated points (56 total = 14 reused + 42 evaluated)**:
  - **W41b `split2` (`r01–r03`)**: `w=0.5` reused from `/scratch/bche/cs433-weight-averaging-6a85a28-w41b/results/split2-r0{1,2,3}`; `w in {0, 0.2, 0.35, 0.65, 0.8, 1}` evaluated (18 evals).
  - **W51 `s123-split2` (`r01–r03`)**: `w=0.5` reused from `/scratch/bche/cs433-weight-averaging-6a85a28-w51/results/w51-s123-split2-r0{1,2,3}`; `w=0` and `w=1` reused from the branches' verified `tail-25` evals; `w in {0.2, 0.35, 0.65, 0.8}` evaluated (12 evals).
  - **W52 `split2-t50` (`r01–r02`)**: `w=0.5` reused from `/scratch/bche/cs433-weight-averaging-0d48585-w52/results/split2-t50-r0{1,2}`; `w in {0, 0.2, 0.35, 0.65, 0.8, 1}` evaluated (12 evals).
- **Budget & verification**: Linear interpolation uses 0 extra training FLOPs, so every evaluated point retains its soup's exact `compute_ledger` (`2,999,941,072,080,076,800` FLOPs $\le 3 \times 10^{18}$; W51 reused single-branch endpoints have `2,915,028,625,006,264,320` FLOPs). Preflight verified all 16 ingredient SHA-256 checksums, all 8 published soup `model_000000.pt` SHA-256 checksums, and bitwise tensor identity for `w=0, 0.5, 1` on `w41b-split2-r01`. All 56 evaluations match `suite == "data/val"` and `OFFICIAL_CONFIG`.

---

## Per-Recipe Average Curves (%)

| Recipe (n) | Metric | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 | Peak mean w | >=1pp beats vs w=0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **W41b split2** (3) | **Overall** | 39.78 ± 2.55 | 45.19 ± 1.81 | 47.48 ± 0.54 | **47.76 ± 0.97** | 47.23 ± 1.77 | 45.12 ± 2.79 | 39.62 ± 3.42 | w=0.5 (47.76%) | None |
| W41b split2 (3) | Arithmetic | 58.67 | 69.17 | 73.00 | 69.83 | 67.50 | 63.83 | 58.33 | — | — |
| W41b split2 (3) | GSM8K Easy | 32.20 | 39.68 | 43.08 | 43.76 | 41.27 | 38.78 | 33.56 | — | — |
| W41b split2 (3) | Python Math | 63.50 | 65.33 | 66.50 | 69.00 | 71.00 | 70.17 | 61.83 | — | — |
| W41b split2 (3) | MBPP Easy | 4.76 | 6.59 | 7.33 | 8.42 | 9.16 | 7.69 | 4.76 | — | — |
| **W51 s123-split2** (3) | **Overall** | 44.46 ± 2.02 | 47.91 ± 1.40 | 49.73 ± 0.97 | **50.04 ± 1.79** | 49.55 ± 2.88 | 48.77 ± 2.69 | 43.64 ± 1.53 | w=0.5 (50.04%) | None |
| W51 s123-split2 (3) | Arithmetic | 72.83 | 82.17 | 83.67 | 85.17 | 84.67 | 81.00 | 72.33 | — | — |
| W51 s123-split2 (3) | GSM8K Easy | 36.96 | 39.00 | 41.72 | 41.95 | 40.14 | 41.27 | 36.73 | — | — |
| W51 s123-split2 (3) | Python Math | 63.67 | 63.50 | 64.00 | 63.50 | 63.50 | 63.67 | 60.00 | — | — |
| W51 s123-split2 (3) | MBPP Easy | 4.40 | 6.96 | 9.52 | 9.52 | 9.89 | 9.16 | 5.49 | — | — |
| **W52 split2-t50** (2) | **Overall** | 42.90 ± 1.34 | 48.45 ± 0.21 | 49.97 ± 1.20 | **50.19 ± 0.53** | 48.87 ± 2.64 | 45.18 ± 3.44 | 37.99 ± 2.08 | w=0.5 (50.19%) | None |
| W52 split2-t50 (2) | Arithmetic | 70.00 | 83.25 | 82.25 | 82.75 | 78.75 | 66.50 | 47.50 | — | — |
| W52 split2-t50 (2) | GSM8K Easy | 31.63 | 40.82 | 44.22 | 43.20 | 42.18 | 40.82 | 32.65 | — | — |
| W52 split2-t50 (2) | Python Math | 67.75 | 64.25 | 69.00 | 68.75 | 68.50 | 66.25 | 65.75 | — | — |
| W52 split2-t50 (2) | MBPP Easy | 2.20 | 5.49 | 4.40 | 6.04 | 6.04 | 7.14 | 6.04 | — | — |

---

## Per-Soup Curves & Peak vs. $w = 0.5$ Noise Check (%)

95% item CIs are paired stratified item bootstraps (20,000 resamples over subsets, seed 433) of `peak - (w=0.5)`; SE is the paired stratified standard error of equal subset weights.

| Soup | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 | Peak w | Peak - w=0.5 (pp) | 95% Item CI (pp) | Within noise? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| w41b-split2-r01 | 37.27 | 43.97 | 47.51 | 48.88 | 49.14 | 47.78 | 43.55 | w=0.65 (49.14) | +0.26 (SE 1.25) | [-2.18, +2.68] | Yes |
| w41b-split2-r02 | 42.36 | 47.28 | 48.00 | 47.28 | 45.65 | 45.36 | 37.99 | w=0.35 (48.00) | +0.73 (SE 1.37) | [-1.95, +3.46] | Yes |
| w41b-split2-r03 | 39.71 | 44.34 | 46.92 | 47.11 | 46.90 | 42.21 | 37.33 | w=0.5 (47.11) | +0.00 (SE 0.00) | [+0.00, +0.00] | Yes (peak is 0.5) |
| w51-s123-split2-r01 | 43.07 | 46.34 | 48.68 | 48.05 | 46.29 | 45.67 | 41.89 | w=0.35 (48.68) | +0.63 (SE 1.23) | [-1.74, +2.99] | Yes |
| w51-s123-split2-r02 | 43.54 | 49.03 | 49.93 | 50.52 | 50.57 | 50.46 | 44.75 | w=0.65 (50.57) | +0.05 (SE 1.23) | [-2.35, +2.46] | Yes |
| w51-s123-split2-r03 | 46.78 | 48.35 | 50.58 | 51.53 | 51.78 | 50.20 | 44.28 | w=0.65 (51.78) | +0.25 (SE 1.25) | [-2.20, +2.69] | Yes |
| w52-split2-t50-r01 | 41.95 | 48.60 | 49.12 | 50.56 | 50.73 | 47.61 | 39.46 | w=0.65 (50.73) | +0.17 (SE 1.27) | [-2.33, +2.68] | Yes |
| w52-split2-t50-r02 | 43.84 | 48.30 | 50.81 | 49.81 | 47.00 | 42.74 | 36.52 | w=0.35 (50.81) | +1.01 (SE 1.27) | [-1.50, +3.47] | Yes |

Notice the directional pattern across individual soups: whenever one ingredient ($A$ at $w=1$ or $B$ at $w=0$) is markedly stronger (e.g., `w41b-r01` has $A=43.55$ vs $B=37.27$; `w41b-r02` has $B=42.36$ vs $A=37.99$; `w52-r02` has $B=43.84$ vs $A=36.52$), the single-replicate peak nudges slightly toward the stronger endpoint ($w=0.65$ or $w=0.35$), while staying flat within `< 1.1 pp` of $w = 0.5$. Across replicates, those random endpoint asymmetries cancel out cleanly so the mean ridge peaks symmetrically at $w = 0.5$.

---

## Per-Soup Subset Details (%)

### w41b-split2-r01 ($A=\text{s101}, B=\text{s102}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 37.27 | 43.97 | 47.51 | 48.88 | 49.14 | 47.78 | 43.55 |
| Arithmetic | 53.00 | 65.50 | 73.50 | 71.50 | 71.50 | 67.00 | 65.00 |
| GSM8K Easy | 27.89 | 38.78 | 43.54 | 44.22 | 42.18 | 40.14 | 34.01 |
| Python Math | 60.50 | 65.00 | 67.50 | 71.00 | 73.00 | 73.00 | 67.50 |
| MBPP Easy | 7.69 | 6.59 | 5.49 | 8.79 | 9.89 | 10.99 | 7.69 |

### w41b-split2-r02 ($A=\text{s201}, B=\text{s202}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 42.36 | 47.28 | 48.00 | 47.28 | 45.65 | 45.36 | 37.99 |
| Arithmetic | 64.00 | 74.00 | 72.50 | 66.50 | 64.00 | 62.50 | 50.50 |
| GSM8K Easy | 32.65 | 40.82 | 44.22 | 44.22 | 40.82 | 43.54 | 36.05 |
| Python Math | 69.50 | 65.50 | 66.50 | 68.50 | 69.00 | 71.00 | 61.00 |
| MBPP Easy | 3.30 | 8.79 | 8.79 | 9.89 | 8.79 | 4.40 | 4.40 |

### w41b-split2-r03 ($A=\text{s301}, B=\text{s302}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 39.71 | 44.34 | 46.92 | 47.11 | 46.90 | 42.21 | 37.33 |
| Arithmetic | 59.00 | 68.00 | 73.00 | 71.50 | 67.00 | 62.00 | 59.50 |
| GSM8K Easy | 36.05 | 39.46 | 41.50 | 42.86 | 40.82 | 32.65 | 30.61 |
| Python Math | 60.50 | 65.50 | 65.50 | 67.50 | 71.00 | 66.50 | 57.00 |
| MBPP Easy | 3.30 | 4.40 | 7.69 | 6.59 | 8.79 | 7.69 | 2.20 |

### w51-s123-split2-r01 ($A=\text{s5101}, B=\text{s5102}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 43.07 | 46.34 | 48.68 | 48.05 | 46.29 | 45.67 | 41.89 |
| Arithmetic | 69.00 | 74.00 | 76.50 | 75.00 | 70.50 | 67.00 | 56.50 |
| GSM8K Easy | 34.69 | 38.78 | 40.82 | 40.82 | 38.78 | 38.78 | 38.78 |
| Python Math | 62.00 | 66.00 | 67.50 | 66.50 | 66.00 | 67.00 | 63.50 |
| MBPP Easy | 6.59 | 6.59 | 9.89 | 9.89 | 9.89 | 9.89 | 8.79 |

### w51-s123-split2-r02 ($A=\text{s5201}, B=\text{s5202}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 43.54 | 49.03 | 49.93 | 50.52 | 50.57 | 50.46 | 44.75 |
| Arithmetic | 73.50 | 89.00 | 88.00 | 89.50 | 90.00 | 86.00 | 83.00 |
| GSM8K Easy | 35.37 | 37.41 | 40.82 | 44.90 | 41.50 | 43.54 | 34.69 |
| Python Math | 62.00 | 62.00 | 61.00 | 60.00 | 62.00 | 63.50 | 58.00 |
| MBPP Easy | 3.30 | 7.69 | 9.89 | 7.69 | 8.79 | 8.79 | 3.30 |

### w51-s123-split2-r03 ($A=\text{s5301}, B=\text{s5302}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 46.78 | 48.35 | 50.58 | 51.53 | 51.78 | 50.20 | 44.28 |
| Arithmetic | 76.00 | 83.50 | 86.50 | 91.00 | 93.50 | 90.00 | 77.50 |
| GSM8K Easy | 40.82 | 40.82 | 43.54 | 40.14 | 40.14 | 41.50 | 36.73 |
| Python Math | 67.00 | 62.50 | 63.50 | 64.00 | 62.50 | 60.50 | 58.50 |
| MBPP Easy | 3.30 | 6.59 | 8.79 | 10.99 | 10.99 | 8.79 | 4.40 |

### w52-split2-t50-r01 ($A=\text{tail1}, B=\text{tail2}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 41.95 | 48.60 | 49.12 | 50.56 | 50.73 | 47.61 | 39.46 |
| Arithmetic | 65.00 | 81.50 | 83.00 | 85.50 | 85.50 | 72.50 | 44.00 |
| GSM8K Easy | 34.69 | 44.22 | 42.18 | 42.86 | 43.54 | 42.86 | 36.73 |
| Python Math | 67.00 | 61.00 | 68.00 | 69.50 | 69.50 | 68.50 | 70.50 |
| MBPP Easy | 1.10 | 7.69 | 3.30 | 4.40 | 4.40 | 6.59 | 6.59 |

### w52-split2-t50-r02 ($A=\text{tail1}, B=\text{tail2}$)

| Subset | w=0 | w=0.2 | w=0.35 | w=0.5 | w=0.65 | w=0.8 | w=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 43.84 | 48.30 | 50.81 | 49.81 | 47.00 | 42.74 | 36.52 |
| Arithmetic | 75.00 | 85.00 | 81.50 | 80.00 | 72.00 | 60.50 | 51.00 |
| GSM8K Easy | 28.57 | 37.41 | 46.26 | 43.54 | 40.82 | 38.78 | 28.57 |
| Python Math | 68.50 | 67.50 | 70.00 | 68.00 | 67.50 | 64.00 | 61.00 |
| MBPP Easy | 3.30 | 3.30 | 5.49 | 7.69 | 7.69 | 7.69 | 5.49 |

---

## Provenance & Reproduction

- **Kuma scratch root**: `/scratch/bche/cs433-soup-interp-gemini` (`56/56` `.done` eval receipts in `results/`).
- **Slurm job**: `5268624_[0-7%6]` (`COMPLETED`, exit `0:0` across all 8 array tasks, wall times `3m25s–5m54s`).
- **Runner files**: [`setup.sh`](setup.sh), [`design.py`](design.py), [`prepare.sh`](prepare.sh), [`run.sh`](run.sh), [`submit.sh`](submit.sh), [`report.py`](report.py), [`watch.py`](watch.py), [`summary.json`](summary.json).
- **Reproduce**:
  ```bash
  bash /scratch/bche/cs433-soup-interp-gemini/runner/prepare.sh
  bash /scratch/bche/cs433-soup-interp-gemini/runner/submit.sh
  /scratch/bche/cs433-marin-integration-9796ab9/repo/.venv/bin/python \
      /scratch/bche/cs433-soup-interp-gemini/runner/report.py \
      /scratch/bche/cs433-soup-interp-gemini \
      /scratch/bche/cs433-soup-interp-gemini/summary.json
  ```
