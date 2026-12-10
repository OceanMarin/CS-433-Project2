## Matched evaluation

The primary endpoint is the mean of all 15 checkpoints. The tail-75 endpoint averages five SFT seeds.

| Base | Endpoint | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |
|---|---|---:|---:|---:|---:|---:|
| W2 | Primary | 37.71% | 50.47% | 34.78% | 61.27% | 4.32% |
| W2 | Tail 75 | 38.36% | 52.80% | 34.83% | 61.20% | 4.62% |

## Paired changes in percentage points

The item interval uses 20,000 stratified bootstrap draws over paired validation items. The SFT-seed interval is a paired t interval over five seed-level differences. Each primary seed-level difference averages the three tails.

| Base vs W2 | Endpoint | Metric | Change | Item 95% CI | SFT seed 95% CI | Gate |
|---|---|---|---:|---|---|---|

## Common held-out bits per byte

Each source uses 10,485,760 positions. The ordered token digests and byte counts must agree with W2.

| Base | FineWeb | FineMath | CodeParrot | Final loader epochs |
|---|---:|---:|---:|---|
| W2 | 1.029535 | 0.681865 | 0.443802 | fineweb=1, finemath_fullbudget=2, codeparrot_fullbudget=2 |

## Checkpoint and calculator receipts

The evaluator uses its frozen solver. Calculator usage is observational and depends on the model's generated answer.

| Base | Endpoint | Mean items with calls / 200 | Mean calls | Mean correct without calls |
|---|---|---:|---:|---:|
| W2 | Primary | 157.20 | 212.13 | 3.00 |
| W2 | Tail 75 | 156.00 | 201.60 | 2.60 |

| Base | SFT seed | Tail | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Items with calls / 200 | Calls | Returns | Correct with calls | Correct without calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W2 | 1 | 50 | 34.77% | 44.00% | 31.29% | 60.50% | 3.30% | 140 | 178 | 178 | 86 | 2 |
| W2 | 1 | 75 | 40.30% | 56.50% | 34.69% | 64.50% | 5.49% | 163 | 218 | 218 | 111 | 2 |
| W2 | 1 | 100 | 34.75% | 37.50% | 34.01% | 62.00% | 5.49% | 144 | 229 | 228 | 72 | 3 |
| W2 | 2 | 50 | 41.28% | 60.00% | 36.73% | 64.00% | 4.40% | 158 | 180 | 180 | 118 | 2 |
| W2 | 2 | 75 | 38.39% | 55.50% | 32.65% | 61.00% | 4.40% | 151 | 182 | 182 | 108 | 3 |
| W2 | 2 | 100 | 40.36% | 59.50% | 36.05% | 61.50% | 4.40% | 175 | 215 | 215 | 117 | 2 |
| W2 | 42 | 50 | 38.05% | 46.50% | 34.01% | 64.00% | 7.69% | 162 | 217 | 217 | 88 | 5 |
| W2 | 42 | 75 | 39.98% | 53.50% | 37.41% | 63.50% | 5.49% | 162 | 199 | 199 | 106 | 1 |
| W2 | 42 | 100 | 39.83% | 59.50% | 34.01% | 62.50% | 3.30% | 174 | 222 | 222 | 117 | 2 |
| W2 | 3 | 50 | 39.29% | 58.00% | 36.05% | 56.50% | 6.59% | 170 | 243 | 243 | 113 | 3 |
| W2 | 3 | 75 | 41.73% | 63.50% | 37.41% | 60.50% | 5.49% | 167 | 203 | 203 | 125 | 2 |
| W2 | 3 | 100 | 39.77% | 60.50% | 38.78% | 56.50% | 3.30% | 152 | 190 | 190 | 116 | 5 |
| W2 | 4 | 50 | 32.39% | 31.00% | 35.37% | 61.00% | 2.20% | 152 | 255 | 254 | 58 | 4 |
| W2 | 4 | 75 | 31.42% | 35.00% | 31.97% | 56.50% | 2.20% | 137 | 206 | 206 | 65 | 5 |
| W2 | 4 | 100 | 33.35% | 36.50% | 31.29% | 64.50% | 1.10% | 151 | 245 | 245 | 69 | 4 |
