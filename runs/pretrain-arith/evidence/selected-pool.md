The 22-shard candidate pool contains 141,477 distinct arithmetic-positive documents with 377,949,208 BPE tokens before the course pipeline. The independent audit indexed 6,202 normalized 13-grams from the 638-item validation suite.

| Selected source | Train documents | BPE tokens | Positive-document BPE tokens | Train/val 13-gram matches |
|---|---:|---:|---:|---:|
| fineweb_arith | 1,759 | 2,347,969 | 2,347,969 | 0/0 |
| finemath_arith | 102,149 | 155,384,055 | 155,384,055 | 0/0 |
| finemath_arith_half | 625,008 | 1,112,990,462 | 368,522,301 | 0/0 |

Shares below use the entire selected training split. Pattern categories can overlap.

| Selected source | Pattern | Documents | BPE tokens in matching documents |
|---|---|---:|---:|
| fineweb_arith | Operation cue next to a verified equation | 22.57% | 31.81% |
| fineweb_arith | Explicit signed result | 1.76% | 5.52% |
| fineweb_arith | Subtraction with a negative result | 1.14% | 2.36% |
| fineweb_arith | Verified parenthesized multi-step expression | 9.49% | 16.28% |
| fineweb_arith | Worked-solution cue | 13.42% | 20.41% |
| fineweb_arith | Price cue | 6.88% | 9.45% |
| fineweb_arith | Verified sum table | 0.00% | 0.00% |
| finemath_arith | Operation cue next to a verified equation | 34.21% | 46.02% |
| finemath_arith | Explicit signed result | 6.89% | 12.40% |
| finemath_arith | Subtraction with a negative result | 3.91% | 7.86% |
| finemath_arith | Verified parenthesized multi-step expression | 12.59% | 21.93% |
| finemath_arith | Worked-solution cue | 30.08% | 41.11% |
| finemath_arith | Price cue | 22.20% | 29.31% |
| finemath_arith | Verified sum table | 0.00% | 0.00% |
| finemath_arith_half | Operation cue next to a verified equation | 6.44% | 10.95% |
| finemath_arith_half | Explicit signed result | 1.23% | 3.20% |
| finemath_arith_half | Subtraction with a negative result | 0.70% | 2.08% |
| finemath_arith_half | Verified parenthesized multi-step expression | 2.28% | 5.27% |
| finemath_arith_half | Worked-solution cue | 5.89% | 11.01% |
| finemath_arith_half | Price cue | 4.34% | 8.04% |
| finemath_arith_half | Verified sum table | 0.00% | 0.00% |
