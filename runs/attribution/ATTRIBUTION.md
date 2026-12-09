# W32 attribution

Fixed endpoints use the equal-weight four-subset score and SFT seeds 1, 2 and 42.

## Ranked eligible fixed recipes

| Rank | Lineage | Mean | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Max FLOPs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | W2 / W25b W28b stacked final | 43.11% | 57.17% | 38.55% | 70.50% | 6.23% | 2.999084409615e+18 |
| 2 | W21 control / Stacked + terminal 5M rlfinal | 43.07% | 58.67% | 38.78% | 69.33% | 5.49% | 2.999042489473e+18 |
| 3 | W21 math60 / Stacked + terminal 5M rlfinal | 41.87% | 49.83% | 39.91% | 71.50% | 6.23% | 2.999073120167e+18 |
| 4 | W2 / W32 original rlfinal | 41.02% | 59.83% | 36.28% | 64.67% | 3.30% | 2.999161217041e+18 |
| 5 | W2 / W25 terminal 5M | 40.75% | 58.33% | 36.05% | 65.33% | 3.30% | 2.999151757349e+18 |
| 6 | W2 / W28 sl256 75 | 40.24% | 55.67% | 34.01% | 68.33% | 2.93% | 2.997140529630e+18 |
| 7 | W17 B / final SFT 75 | 40.08% | 62.50% | 35.83% | 58.33% | 3.66% | 2.997140529630e+18 |
| 8 | W2 / W25b control | 39.87% | 52.67% | 39.91% | 64.33% | 2.56% | 2.999149633478e+18 |
| 9 | W21 control / W25 terminal 5M rlfinal | 39.85% | 52.83% | 36.73% | 66.17% | 3.66% | 2.999127503138e+18 |
| 10 | W2 / W28 horizon 75 | 39.58% | 54.83% | 36.96% | 62.50% | 4.03% | 2.997140529630e+18 |
| 11 | W2 / final SFT 75 | 39.55% | 55.17% | 34.92% | 63.00% | 5.13% | 2.997140529630e+18 |
| 12 | W2 / W25b large-code | 39.55% | 55.00% | 37.41% | 62.50% | 3.30% | 2.996436251707e+18 |
| 13 | W2 / W28b stacked 75 | 39.47% | 50.67% | 36.73% | 65.33% | 5.13% | 2.997140529630e+18 |
| 14 | W2 / W25 tail 50 + 3.2M | 39.37% | 53.17% | 35.83% | 63.00% | 5.49% | 2.999212969676e+18 |
| 15 | W2 / W25b large-mixed | 39.33% | 54.17% | 35.83% | 63.67% | 3.66% | 2.996700939850e+18 |
| 16 | W2 / W25b W28b control final | 38.47% | 52.17% | 37.41% | 61.00% | 3.30% | 2.999142697389e+18 |
| 17 | W17 A / final SFT 75 | 38.33% | 53.50% | 36.51% | 58.17% | 5.13% | 2.997140529630e+18 |
| 18 | W21 math60 / final SFT 75 | 37.91% | 49.67% | 34.47% | 62.00% | 5.49% | 2.997140529630e+18 |
| 19 | W21 math60 / W25 terminal 5M rlfinal | 37.30% | 47.33% | 31.97% | 65.50% | 4.40% | 2.999136432280e+18 |
| 20 | W2 / W28 control 75 | 36.79% | 45.67% | 35.37% | 62.83% | 3.30% | 2.997140529630e+18 |
| 21 | W2 / W28b control 75 | 35.93% | 46.33% | 35.37% | 56.50% | 5.49% | 2.997140529630e+18 |
| 22 | W2 / W28b sl256 75 | 35.03% | 37.50% | 34.69% | 63.17% | 4.76% | 2.997140529630e+18 |
| 23 | W2 / W28 rebalance 75 | 32.27% | 41.00% | 27.21% | 58.67% | 2.20% | 2.997140529630e+18 |

- W17 A / W32 original rlfinal — pending 1, 2, 42.
- W2 / W32 sl256 rlfinal — pending 1, 2, 42.
- W17 A / W32 sl256 rlfinal — pending 1, 2, 42.
- W2 / W32 stacked rlfinal — pending 1, 2, 42.
- W17 A / W32 stacked rlfinal — pending 1, 2, 42.

## Waterfall from historical W2 at tail 75

**39.55% → 43.11%** for W2 / W25b W28b stacked final.

| Contrast | Effect (pp) | Paired item 95% (pp) | Paired SFT seed 95% (pp) | W22 sensitivity (pp) |
|---|---:|---|---|---|
| Pretraining, same frozen W2 base | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | — |
| Parent and tail reallocation | +2.27 | [+0.04, +4.52] | [-6.43, +10.96] | — |
| Code RL from the exact start | +1.29 | [+0.24, +2.37] | [-0.09, +2.67] | — |
| Base × recipe interaction, same frozen base | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | — |
| Total | +3.56 | [+1.27, +5.83] | [-5.62, +12.73] | — |

## Fixed-base recipe comparisons

| Contrast | Effect (pp) | Paired item 95% (pp) | Paired SFT seed 95% (pp) | W22 sensitivity (pp) |
|---|---:|---|---|---|
| W25 reallocation to tail 25 | +0.34 | [-1.59, +2.27] | [-5.91, +6.59] | — |
| W25 code RL increment | +0.86 | [-0.20, +1.95] | [-1.85, +3.58] | — |
| W28 SL256 vs same-array control | +3.44 | [+1.17, +5.67] | [-4.10, +10.98] | — |
| W28 horizon vs same-array control | +2.79 | [+0.70, +4.87] | [-7.18, +12.76] | — |
| W28b SL256 vs same-array control | -0.89 | [-3.15, +1.31] | [-10.49, +8.70] | — |
| W28b stacked vs same-array control | +3.54 | [+1.17, +5.82] | [-5.60, +12.68] | — |
| W17 A vs historical W2 | -1.23 | [-3.59, +1.14] | [-7.55, +5.10] | — |
| W17 B vs historical W2 | +0.53 | [-1.81, +2.85] | [-3.72, +4.77] | — |
| W2 / W32 original · code RL increment | +1.13 | [-0.00, +2.26] | [-1.36, +3.61] | — |
| W17 A / W32 original · code RL increment | Pending | — | — | — |
| W2 / W32 sl256 · code RL increment | Pending | — | — | — |
| W17 A / W32 sl256 · code RL increment | Pending | — | — | — |
| W2 / W32 stacked · code RL increment | Pending | — | — | — |
| W17 A / W32 stacked · code RL increment | Pending | — | — | — |
| W2 / W25b W28b control · code RL increment | +0.64 | [-0.38, +1.65] | [-4.97, +6.25] | — |
| W2 / W25b W28b stacked · code RL increment | +1.29 | [+0.24, +2.37] | [-0.09, +2.67] | — |
| W25b W28b stacked vs control after RL | +4.64 | [+2.38, +6.94] | [-6.41, +15.69] | — |
| W32 W2 fixed-start replay vs historical W25 | +0.27 | [-0.45, +0.99] | [+0.03, +0.50] | — |
| W21 control / W25 terminal 5M · RL from exact tail 25 | +0.01 | [-0.98, +0.97] | [-2.52, +2.53] | — |
| W21 math60 / W25 terminal 5M · RL from exact tail 25 | +1.39 | [+0.40, +2.41] | [-0.54, +3.33] | — |
| W21 control / Stacked + terminal 5M · RL from exact tail 25 | +2.00 | [+0.90, +3.13] | [-0.14, +4.14] | — |
| W21 math60 / Stacked + terminal 5M · RL from exact tail 25 | +2.18 | [+1.10, +3.28] | [+0.23, +4.12] | — |

## Factorial · W21 warmdown mixture × post-training

| Endpoint | Control mean | Candidate mean |
|---|---:|---:|
| Final SFT tail 75 | 35.36% | 37.91% |
| W25 terminal 5M | 39.85% | 37.30% |
| Stacked + terminal 5M | 43.07% | 41.87% |

| Contrast | Effect (pp) | Paired item 95% (pp) | Paired SFT seed 95% (pp) | W22 sensitivity (pp) |
|---|---:|---|---|---|
| Historical W2 → fresh control | -4.19 | [-6.36, -2.06] | [-16.71, +8.32] | [-10.82, +2.43] / [-22.49, +14.10] |
| Base effect at reference recipe | +2.55 | [+0.33, +4.81] | [-8.89, +13.98] | [-4.08, +9.17] / [-15.75, +20.84] |
| W25 terminal 5M · recipe effect on control | +4.49 | [+2.48, +6.46] | [-2.85, +11.83] | — |
| W25 terminal 5M · recipe effect on candidate | -0.61 | [-2.63, +1.45] | [-7.68, +6.47] | — |
| W25 terminal 5M · base effect at this recipe | -2.55 | [-4.84, -0.26] | [-14.23, +9.13] | [-9.17, +4.08] / [-20.84, +15.75] |
| W25 terminal 5M · interaction | -5.10 | [-8.05, -2.13] | [-15.95, +5.76] | — |
| W25 terminal 5M · total change | +1.94 | [-0.26, +4.15] | [-3.52, +7.40] | [-4.68, +8.57] / [-16.35, +20.24] |
| Stacked + terminal 5M · recipe effect on control | +7.71 | [+5.41, +10.02] | [-7.37, +22.79] | — |
| Stacked + terminal 5M · recipe effect on candidate | +3.96 | [+1.54, +6.38] | [+1.48, +6.44] | — |
| Stacked + terminal 5M · base effect at this recipe | -1.20 | [-3.65, +1.29] | [-6.91, +4.51] | [-7.82, +5.42] / [-19.49, +17.09] |
| Stacked + terminal 5M · interaction | -3.75 | [-7.09, -0.44] | [-20.84, +13.34] | — |
| Stacked + terminal 5M · total change | +6.51 | [+4.20, +8.88] | [-2.87, +15.88] | [-0.12, +13.13] / [-11.79, +24.80] |

## Factorial · W17 A × recipe with historical W2 reference

| Endpoint | Control mean | Candidate mean |
|---|---:|---:|
| Final SFT tail 75 | 39.55% | 38.33% |
| original 5M RL | 41.02% | Pending (0/3 seeds) |
| sl256 SFT 75 | Pending (0/3 seeds) | Pending (0/3 seeds) |
| sl256 5M RL | Pending (0/3 seeds) | Pending (0/3 seeds) |
| stacked SFT 75 | Pending (0/3 seeds) | Pending (0/3 seeds) |
| stacked 5M RL | Pending (0/3 seeds) | Pending (0/3 seeds) |

| Contrast | Effect (pp) | Paired item 95% (pp) | Paired SFT seed 95% (pp) | W22 sensitivity (pp) |
|---|---:|---|---|---|
| Base effect at reference recipe | -1.23 | [-3.59, +1.14] | [-7.55, +5.10] | [-7.85, +5.40] / [-19.52, +17.07] |
| original 5M RL · recipe effect on control | +1.47 | [-0.44, +3.35] | [-6.51, +9.44] | — |
| original 5M RL · recipe effect on candidate | Pending | — | — | — |
| original 5M RL · base effect at this recipe | Pending | — | — | — |
| original 5M RL · interaction | Pending | — | — | — |
| original 5M RL · total change | Pending | — | — | — |
| sl256 SFT 75 · recipe effect on control | Pending | — | — | — |
| sl256 SFT 75 · recipe effect on candidate | Pending | — | — | — |
| sl256 SFT 75 · base effect at this recipe | Pending | — | — | — |
| sl256 SFT 75 · interaction | Pending | — | — | — |
| sl256 SFT 75 · total change | Pending | — | — | — |
| sl256 5M RL · recipe effect on control | Pending | — | — | — |
| sl256 5M RL · recipe effect on candidate | Pending | — | — | — |
| sl256 5M RL · base effect at this recipe | Pending | — | — | — |
| sl256 5M RL · interaction | Pending | — | — | — |
| sl256 5M RL · total change | Pending | — | — | — |
| stacked SFT 75 · recipe effect on control | Pending | — | — | — |
| stacked SFT 75 · recipe effect on candidate | Pending | — | — | — |
| stacked SFT 75 · base effect at this recipe | Pending | — | — | — |
| stacked SFT 75 · interaction | Pending | — | — | — |
| stacked SFT 75 · total change | Pending | — | — | — |
| stacked 5M RL · recipe effect on control | Pending | — | — | — |
| stacked 5M RL · recipe effect on candidate | Pending | — | — | — |
| stacked 5M RL · base effect at this recipe | Pending | — | — | — |
| stacked 5M RL · interaction | Pending | — | — | — |
| stacked 5M RL · total change | Pending | — | — | — |

## W17 fresh-control sensitivity

Cross-study contrasts use the common seed trio. The pooled control weights each distinct rebuild equally.

| Contrast | Effect (pp) | Paired item 95% (pp) | Paired SFT seed 95% (pp) | W22 sensitivity (pp) |
|---|---:|---|---|---|
| W17 A vs historical W2 · Arithmetic | -1.67 | [-7.67, +4.33] | [-6.37, +3.04] | — |
| W17 A vs W21 / fresh control | +2.97 | [+0.57, +5.37] | [-10.85, +16.78] | [-3.66, +9.59] / [-15.33, +21.26] |
| W17 B vs historical W2 · Arithmetic | +7.33 | [+2.17, +12.50] | [-7.01, +21.68] | — |
| W17 B vs W21 / fresh control | +4.72 | [+2.45, +7.00] | [-4.82, +14.26] | [-1.90, +11.35] / [-13.57, +23.02] |

- W21 / fresh control · 35.36%
- W24 / fresh control · pending eligible seed trio
- W29 / fresh control · pending eligible seed trio
- W31 / fresh control · pending eligible seed trio

## Validation-selected endpoints

- Historical W2 SFT · peak fixed-checkpoint mean 39.55% (W2 / final SFT 75). Peak individual 41.28% (seed 2, W2 / final SFT 50).
- Historical W25 5M · peak fixed-checkpoint mean 40.76% (W2 / W25 RL 50). Peak individual 43.53% (seed 42, W2 / W25 terminal 5M).
- W28 SL256 · peak fixed-checkpoint mean 40.37% (W2 / W28 sl256 100). Peak individual 44.63% (seed 42, W2 / W28 sl256 100).
- W28b stacked · peak fixed-checkpoint mean 39.99% (W2 / W28b stacked 50). Peak individual 44.75% (seed 2, W2 / W28b stacked 75).
- W17 A · peak fixed-checkpoint mean 38.57% (W17 A / final SFT 100). Peak individual 41.42% (seed 1, W17 A / final SFT 100).
- W17 B · peak fixed-checkpoint mean 40.08% (W17 B / final SFT 75). Peak individual 40.78% (seed 42, W17 B / final SFT 75).
- W2 / W32 original · peak fixed-checkpoint mean 41.02% (W2 / W32 original rlfinal). Peak individual 43.69% (seed 42, W2 / W32 original rlfinal).
- W2 / W25b W28b control · peak fixed-checkpoint mean 38.47% (W2 / W25b W28b control final). Peak individual 39.87% (seed 42, W2 / W25b W28b control final).
- W2 / W25b W28b stacked · peak fixed-checkpoint mean 43.11% (W2 / W25b W28b stacked final). Peak individual 46.02% (seed 2, W2 / W25b W28b stacked final).
- W21 control / W25 terminal 5M · peak fixed-checkpoint mean 40.54% (W21 control / W25 terminal 5M rl25). Peak individual 45.61% (seed 42, W21 control / W25 terminal 5M rlfinal).
- W21 math60 / W25 terminal 5M · peak fixed-checkpoint mean 37.30% (W21 math60 / W25 terminal 5M rlfinal). Peak individual 39.69% (seed 42, W21 math60 / W25 terminal 5M rl50).
- W21 control / Stacked + terminal 5M · peak fixed-checkpoint mean 43.07% (W21 control / Stacked + terminal 5M rlfinal). Peak individual 45.14% (seed 2, W21 control / Stacked + terminal 5M rlfinal).
- W21 math60 / Stacked + terminal 5M · peak fixed-checkpoint mean 41.87% (W21 math60 / Stacked + terminal 5M rlfinal). Peak individual 43.30% (seed 2, W21 math60 / Stacked + terminal 5M rlfinal).

## Uncertainty

Item intervals use 20,000 paired draws within subsets. Paired t intervals use three seed differences on the fixed suite and two degrees of freedom. Both condition on the trained bases. The base-sensitivity columns use ±1.96 × √2 × 2.39 pp (pretraining-seed pilot) and ±1.96 × √2 × 6.60 pp (cold rebuild plus execution), assuming independent base deviations. These are illustrative bands with one pilot contrast per SD and exclude conditional item and SFT uncertainty. A single pretraining pair leaves the population uncertainty of base and interaction effects unidentified. [W22 variance audit](../variance-audit/RESULTS.md)
