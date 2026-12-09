## Checkpoint scores

| Arm | SFT seed | Tail update | Score | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Arithmetic items with calls | Total FLOPs | MBPP target share | Short-GSM8K target share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical final recipe | 1 | 50 | 34.77% | 44.00% | 31.29% | 60.50% | 3.30% | 140 | 2.994340e+18 | 1.87% | 0.00% |
| Historical final recipe | 2 | 50 | 41.28% | 60.00% | 36.73% | 64.00% | 4.40% | 158 | 2.994340e+18 | 1.87% | 0.00% |
| Historical final recipe | 42 | 50 | 38.05% | 46.50% | 34.01% | 64.00% | 7.69% | 162 | 2.994340e+18 | 1.92% | 0.00% |
| Historical final recipe | 1 | 75 | 40.30% | 56.50% | 34.69% | 64.50% | 5.49% | 163 | 2.997141e+18 | 1.95% | 0.00% |
| Historical final recipe | 2 | 75 | 38.39% | 55.50% | 32.65% | 61.00% | 4.40% | 151 | 2.997141e+18 | 1.89% | 0.00% |
| Historical final recipe | 42 | 75 | 39.98% | 53.50% | 37.41% | 63.50% | 5.49% | 162 | 2.997141e+18 | 1.95% | 0.00% |
| Historical final recipe | 1 | 100 | 34.75% | 37.50% | 34.01% | 62.00% | 5.49% | 144 | 2.999941e+18 | 1.93% | 0.00% |
| Historical final recipe | 2 | 100 | 40.36% | 59.50% | 36.05% | 61.50% | 4.40% | 175 | 2.999941e+18 | 1.93% | 0.00% |
| Historical final recipe | 42 | 100 | 39.83% | 59.50% | 34.01% | 62.50% | 3.30% | 174 | 2.999941e+18 | 1.93% | 0.00% |
| Control rerun | 1 | 50 | 35.70% | 44.50% | 34.01% | 61.00% | 3.30% | 142 | 2.994340e+18 | 1.87% | 0.00% |
| Control rerun | 2 | 50 | 41.20% | 59.50% | 37.41% | 63.50% | 4.40% | 154 | 2.994340e+18 | 1.87% | 0.00% |
| Control rerun | 42 | 50 | 37.63% | 46.00% | 33.33% | 63.50% | 7.69% | 158 | 2.994340e+18 | 1.92% | 0.00% |
| Control rerun | 1 | 75 | 40.50% | 57.00% | 34.01% | 65.50% | 5.49% | 165 | 2.997141e+18 | 1.95% | 0.00% |
| Control rerun | 2 | 75 | 39.02% | 55.00% | 34.69% | 62.00% | 4.40% | 156 | 2.997141e+18 | 1.89% | 0.00% |
| Control rerun | 42 | 75 | 41.02% | 54.50% | 38.10% | 66.00% | 5.49% | 164 | 2.997141e+18 | 1.95% | 0.00% |
| Control rerun | 1 | 100 | 33.38% | 38.50% | 30.61% | 60.00% | 4.40% | 148 | 2.999941e+18 | 1.93% | 0.00% |
| Control rerun | 2 | 100 | 39.96% | 57.00% | 36.05% | 63.50% | 3.30% | 173 | 2.999941e+18 | 1.93% | 0.00% |
| Control rerun | 42 | 100 | 39.42% | 62.50% | 31.97% | 61.00% | 2.20% | 172 | 2.999941e+18 | 1.93% | 0.00% |
| Complete MBPP ×28 | 1 | 50 | 37.54% | 49.50% | 35.37% | 62.00% | 3.30% | 156 | 2.994340e+18 | 4.47% | 0.00% |
| Complete MBPP ×28 | 2 | 50 | 39.79% | 61.00% | 36.05% | 61.00% | 1.10% | 166 | 2.994340e+18 | 4.26% | 0.00% |
| Complete MBPP ×28 | 42 | 50 | 40.46% | 62.00% | 32.65% | 59.50% | 7.69% | 160 | 2.994340e+18 | 4.22% | 0.00% |
| Complete MBPP ×28 | 1 | 75 | 38.85% | 49.50% | 34.69% | 63.50% | 7.69% | 149 | 2.997141e+18 | 4.53% | 0.00% |
| Complete MBPP ×28 | 2 | 75 | 40.00% | 63.00% | 31.29% | 63.50% | 2.20% | 166 | 2.997141e+18 | 4.33% | 0.00% |
| Complete MBPP ×28 | 42 | 75 | 36.63% | 48.00% | 33.33% | 57.50% | 7.69% | 181 | 2.997141e+18 | 4.30% | 0.00% |
| Complete MBPP ×28 | 1 | 100 | 38.03% | 49.00% | 34.01% | 62.50% | 6.59% | 147 | 2.999941e+18 | 4.47% | 0.00% |
| Complete MBPP ×28 | 2 | 100 | 43.27% | 74.00% | 35.37% | 61.50% | 2.20% | 188 | 2.999941e+18 | 4.23% | 0.00% |
| Complete MBPP ×28 | 42 | 100 | 37.89% | 53.50% | 31.97% | 59.50% | 6.59% | 183 | 2.999941e+18 | 4.28% | 0.00% |
| Short GSM8K calls +8 | 1 | 50 | 37.04% | 46.50% | 31.97% | 67.50% | 2.20% | 144 | 2.994340e+18 | 1.81% | 8.06% |
| Short GSM8K calls +8 | 2 | 50 | 40.57% | 67.50% | 34.69% | 59.00% | 1.10% | 181 | 2.994340e+18 | 1.77% | 8.04% |
| Short GSM8K calls +8 | 42 | 50 | 41.83% | 54.50% | 40.14% | 65.00% | 7.69% | 174 | 2.994340e+18 | 1.72% | 7.62% |
| Short GSM8K calls +8 | 1 | 75 | 36.00% | 45.00% | 31.29% | 65.50% | 2.20% | 162 | 2.997141e+18 | 1.81% | 8.07% |
| Short GSM8K calls +8 | 2 | 75 | 39.66% | 62.50% | 33.33% | 59.50% | 3.30% | 158 | 2.997141e+18 | 1.84% | 8.01% |
| Short GSM8K calls +8 | 42 | 75 | 37.01% | 47.50% | 32.65% | 63.50% | 4.40% | 168 | 2.997141e+18 | 1.73% | 7.70% |
| Short GSM8K calls +8 | 1 | 100 | 35.38% | 50.50% | 29.93% | 60.00% | 1.10% | 151 | 2.999941e+18 | 1.84% | 7.94% |
| Short GSM8K calls +8 | 2 | 100 | 39.66% | 60.50% | 33.33% | 61.50% | 3.30% | 150 | 2.999941e+18 | 1.82% | 7.95% |
| Short GSM8K calls +8 | 42 | 100 | 33.67% | 33.00% | 35.37% | 63.00% | 3.30% | 111 | 2.999941e+18 | 1.72% | 7.75% |
| 256 positions | 1 | 50 | 35.38% | 36.00% | 36.73% | 65.50% | 3.30% | 175 | 2.994340e+18 | 1.75% | 0.00% |
| 256 positions | 2 | 50 | 38.46% | 54.00% | 32.65% | 65.00% | 2.20% | 178 | 2.994340e+18 | 1.78% | 0.00% |
| 256 positions | 42 | 50 | 34.99% | 38.00% | 32.65% | 66.00% | 3.30% | 145 | 2.994340e+18 | 1.81% | 0.00% |
| 256 positions | 1 | 75 | 36.18% | 45.00% | 29.93% | 66.50% | 3.30% | 179 | 2.997141e+18 | 1.75% | 0.00% |
| 256 positions | 2 | 75 | 40.07% | 62.00% | 34.69% | 62.50% | 1.10% | 170 | 2.997141e+18 | 1.78% | 0.00% |
| 256 positions | 42 | 75 | 37.41% | 46.50% | 33.33% | 66.50% | 3.30% | 151 | 2.997141e+18 | 1.82% | 0.00% |
| 256 positions | 1 | 100 | 36.55% | 42.50% | 34.01% | 67.50% | 2.20% | 179 | 2.999941e+18 | 1.80% | 0.00% |
| 256 positions | 2 | 100 | 43.69% | 65.00% | 35.37% | 70.00% | 4.40% | 162 | 2.999941e+18 | 1.83% | 0.00% |
| 256 positions | 42 | 100 | 40.89% | 55.00% | 36.05% | 67.00% | 5.49% | 150 | 2.999941e+18 | 1.79% | 0.00% |

## Three-seed means and paired differences

Differences are in percentage points. Item intervals use 20,000 stratified resamples with equal subset weight. Seed intervals are paired t intervals with two degrees of freedom.

| Arm | Tail update | Mean score | Seed SD | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ vs control rerun | Item 95% CI | Seed 95% CI | Δ vs historical | Item 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| Historical final recipe | 50 | 38.04% | 3.26 | 50.17% | 34.01% | 62.83% | 5.13% | -0.14 | [-0.83, +0.52] | [-1.89, +1.60] | — | — |
| Historical final recipe | 75 | 39.55% | 1.02 | 55.17% | 34.92% | 63.00% | 5.13% | -0.63 | [-1.52, +0.27] | [-1.67, +0.42] | — | — |
| Historical final recipe | 100 | 38.31% | 3.10 | 52.17% | 34.69% | 62.00% | 4.40% | +0.73 | [-0.30, +1.75] | [-0.66, +2.12] | — | — |
| Control rerun | 50 | 38.18% | 2.79 | 50.00% | 34.92% | 62.67% | 5.13% | — | — | — | +0.14 | [-0.52, +0.82] |
| Control rerun | 75 | 40.18% | 1.04 | 55.50% | 35.60% | 64.50% | 5.13% | — | — | — | +0.63 | [-0.25, +1.51] |
| Control rerun | 100 | 37.59% | 3.66 | 52.67% | 32.88% | 61.50% | 3.30% | — | — | — | -0.73 | [-1.75, +0.30] |
| Complete MBPP ×28 | 50 | 39.26% | 1.53 | 57.50% | 34.69% | 60.83% | 4.03% | +1.09 | [-0.89, +3.11] | [-4.43, +6.60] | +1.23 | [-0.77, +3.21] |
| Complete MBPP ×28 | 75 | 38.49% | 1.71 | 53.50% | 33.11% | 61.50% | 5.86% | -1.69 | [-3.66, +0.24] | [-8.36, +4.98] | -1.06 | [-3.06, +0.88] |
| Complete MBPP ×28 | 100 | 39.73% | 3.07 | 58.83% | 33.79% | 61.17% | 5.13% | +2.14 | [+0.24, +4.04] | [-5.93, +10.21] | +1.41 | [-0.47, +3.30] |
| Short GSM8K calls +8 | 50 | 39.82% | 2.48 | 56.17% | 35.60% | 63.83% | 3.66% | +1.64 | [-0.37, +3.66] | [-4.40, +7.67] | +1.78 | [-0.24, +3.83] |
| Short GSM8K calls +8 | 75 | 37.56% | 1.89 | 51.67% | 32.43% | 62.83% | 3.30% | -2.63 | [-4.79, -0.44] | [-9.67, +4.42] | -2.00 | [-4.12, +0.10] |
| Short GSM8K calls +8 | 100 | 36.24% | 3.08 | 48.00% | 32.88% | 61.50% | 2.56% | -1.35 | [-3.38, +0.72] | [-11.24, +8.54] | -2.08 | [-4.16, -0.01] |
| 256 positions | 50 | 36.28% | 1.90 | 42.67% | 34.01% | 65.50% | 2.93% | -1.90 | [-3.88, +0.08] | [-5.31, +1.50] | -1.76 | [-3.75, +0.20] |
| 256 positions | 75 | 37.89% | 1.99 | 51.17% | 32.65% | 65.17% | 2.56% | -2.29 | [-4.28, -0.30] | [-9.54, +4.96] | -1.67 | [-3.63, +0.28] |
| 256 positions | 100 | 40.38% | 3.60 | 54.17% | 35.15% | 68.17% | 4.03% | +2.79 | [+0.86, +4.74] | [-0.13, +5.72] | +2.06 | [+0.04, +4.07] |

## Selection receipts

```json
{
 "c-s1": {
  "seed": 1,
  "max_tokens": 193,
  "mbpp_complete": false,
  "gsm8k_short_extra": 0.0,
  "mixture_rows": 154668,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows)"
 },
 "c-s2": {
  "seed": 2,
  "max_tokens": 193,
  "mbpp_complete": false,
  "gsm8k_short_extra": 0.0,
  "mixture_rows": 154668,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows)"
 },
 "c-s42": {
  "seed": 42,
  "max_tokens": 193,
  "mbpp_complete": false,
  "gsm8k_short_extra": 0.0,
  "mixture_rows": 154668,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows)"
 },
 "g-s1": {
  "seed": 1,
  "max_tokens": 193,
  "mbpp_complete": false,
  "gsm8k_short_extra": 8.0,
  "gsm8k_short": {
   "rows": 2288,
   "of": 7100,
   "sha256": "f55f1d09a88b78abbcfc37431ea79dc267e7bbec2c0ff270b134bf98c39d28ec"
  },
  "mixture_rows": 172972,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows), gsm8k_short x8 (2,288 rows)"
 },
 "g-s2": {
  "seed": 2,
  "max_tokens": 193,
  "mbpp_complete": false,
  "gsm8k_short_extra": 8.0,
  "gsm8k_short": {
   "rows": 2288,
   "of": 7100,
   "sha256": "f55f1d09a88b78abbcfc37431ea79dc267e7bbec2c0ff270b134bf98c39d28ec"
  },
  "mixture_rows": 172972,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows), gsm8k_short x8 (2,288 rows)"
 },
 "g-s42": {
  "seed": 42,
  "max_tokens": 193,
  "mbpp_complete": false,
  "gsm8k_short_extra": 8.0,
  "gsm8k_short": {
   "rows": 2288,
   "of": 7100,
   "sha256": "f55f1d09a88b78abbcfc37431ea79dc267e7bbec2c0ff270b134bf98c39d28ec"
  },
  "mixture_rows": 172972,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows), gsm8k_short x8 (2,288 rows)"
 },
 "m-s1": {
  "seed": 1,
  "max_tokens": 193,
  "mbpp_complete": true,
  "gsm8k_short_extra": 0.0,
  "mbpp": {
   "rows": 346,
   "of": 446,
   "sha256": "ed2c4d19b07e58f27da4eec2bf6a5104c017de22214da085b2a77b6287fa2ba2"
  },
  "mixture_rows": 160788,
  "description": "gsm8k x16 (7,100 rows), mbpp x28 (346 rows), tinygsm x0.125 (300,000 rows)"
 },
 "m-s2": {
  "seed": 2,
  "max_tokens": 193,
  "mbpp_complete": true,
  "gsm8k_short_extra": 0.0,
  "mbpp": {
   "rows": 346,
   "of": 446,
   "sha256": "ed2c4d19b07e58f27da4eec2bf6a5104c017de22214da085b2a77b6287fa2ba2"
  },
  "mixture_rows": 160788,
  "description": "gsm8k x16 (7,100 rows), mbpp x28 (346 rows), tinygsm x0.125 (300,000 rows)"
 },
 "m-s42": {
  "seed": 42,
  "max_tokens": 193,
  "mbpp_complete": true,
  "gsm8k_short_extra": 0.0,
  "mbpp": {
   "rows": 346,
   "of": 446,
   "sha256": "ed2c4d19b07e58f27da4eec2bf6a5104c017de22214da085b2a77b6287fa2ba2"
  },
  "mixture_rows": 160788,
  "description": "gsm8k x16 (7,100 rows), mbpp x28 (346 rows), tinygsm x0.125 (300,000 rows)"
 },
 "s-s1": {
  "seed": 1,
  "max_tokens": 257,
  "mbpp_complete": false,
  "gsm8k_short_extra": 0.0,
  "mixture_rows": 154668,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows)"
 },
 "s-s2": {
  "seed": 2,
  "max_tokens": 257,
  "mbpp_complete": false,
  "gsm8k_short_extra": 0.0,
  "mixture_rows": 154668,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows)"
 },
 "s-s42": {
  "seed": 42,
  "max_tokens": 257,
  "mbpp_complete": false,
  "gsm8k_short_extra": 0.0,
  "mixture_rows": 154668,
  "description": "gsm8k x16 (7,100 rows), mbpp x8 (446 rows), tinygsm x0.125 (300,000 rows)"
 }
}
```

Lineage FLOPs by parent: seed 1: 50 → 2.994340e+18, 75 → 2.997141e+18, 100 → 2.999941e+18; seed 2: 50 → 2.994340e+18, 75 → 2.997141e+18, 100 → 2.999941e+18; seed 42: 50 → 2.994340e+18, 75 → 2.997141e+18, 100 → 2.999941e+18
