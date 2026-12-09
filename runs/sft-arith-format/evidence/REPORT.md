## Three-seed means

Tail update 75 is primary. Paired intervals compare with the same-array control at the same step.
Item intervals resample 20,000 times within subsets. Seed intervals use paired t intervals over three seeds.

| Arm | Update | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall Δ pp | Item 95% CI | Seed 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Control | 75 | 40.56% | 56.67% | 36.96% | 63.50% | 5.13% | — | — | — |
| Structured GSM8K | 75 | 37.71% | 52.83% | 32.88% | 61.83% | 3.30% | -2.85 | [-4.93, -0.75] | [-11.63, +5.93] |
| Direct MetaMathQA | 75 | 36.71% | 50.17% | 31.29% | 61.33% | 4.03% | -3.86 | [-5.91, -1.83] | [-12.48, +4.76] |
| Control | 50 | 38.32% | 49.50% | 35.15% | 63.50% | 5.13% | — | — | — |
| Structured GSM8K | 50 | 37.14% | 45.67% | 35.15% | 63.33% | 4.40% | -1.18 | [-3.15, +0.82] | [-3.05, +0.68] |
| Direct MetaMathQA | 50 | 36.94% | 47.00% | 33.56% | 63.17% | 4.03% | -1.38 | [-3.22, +0.45] | [-3.60, +0.84] |
| Control | 100 | 37.78% | 51.00% | 34.47% | 62.00% | 3.66% | — | — | — |
| Structured GSM8K | 100 | 37.90% | 53.17% | 34.01% | 59.67% | 4.76% | +0.12 | [-1.76, +2.01] | [-5.81, +6.05] |
| Direct MetaMathQA | 100 | 36.43% | 45.00% | 35.37% | 61.33% | 4.03% | -1.35 | [-3.36, +0.65] | [-3.78, +1.08] |

Validation-selected peak for Control was 40.56% at tail update 75.

Validation-selected peak for Structured GSM8K was 37.90% at tail update 100.

Validation-selected peak for Direct MetaMathQA was 36.94% at tail update 50.

## Arithmetic at tail update 75

| Arm | Group | Correct / trials | Called / trials | Returned / trials | Correct / called |
|---|---|---:|---:|---:|---:|
| Control | addition | 150/222 (67.6%) | 163/222 (73.4%) | 163/222 | 147/163 |
| Control | addition, positive | 150/222 (67.6%) | 163/222 (73.4%) | 163/222 | 147/163 |
| Control | all | 340/600 (56.7%) | 476/600 (79.3%) | 475/600 | 332/476 |
| Control | compound | 14/39 (35.9%) | 35/39 (89.7%) | 35/39 | 14/35 |
| Control | compound, negative | 0/3 (0.0%) | 3/3 (100.0%) | 3/3 | 0/3 |
| Control | compound, positive | 14/36 (38.9%) | 32/36 (88.9%) | 32/36 | 14/32 |
| Control | multiplication | 82/129 (63.6%) | 118/129 (91.5%) | 118/129 | 79/118 |
| Control | multiplication, positive | 81/126 (64.3%) | 116/126 (92.1%) | 116/126 | 78/116 |
| Control | multiplication, zero | 1/3 (33.3%) | 2/3 (66.7%) | 2/3 | 1/2 |
| Control | negative | 5/75 (6.7%) | 61/75 (81.3%) | 61/75 | 5/61 |
| Control | positive | 332/519 (64.0%) | 410/519 (79.0%) | 409/519 | 324/410 |
| Control | subtraction | 94/210 (44.8%) | 160/210 (76.2%) | 159/210 | 92/160 |
| Control | subtraction, negative | 5/72 (6.9%) | 58/72 (80.6%) | 58/72 | 5/58 |
| Control | subtraction, positive | 87/135 (64.4%) | 99/135 (73.3%) | 98/135 | 85/99 |
| Control | subtraction, zero | 2/3 (66.7%) | 3/3 (100.0%) | 3/3 | 2/3 |
| Control | zero | 3/6 (50.0%) | 5/6 (83.3%) | 5/6 | 3/5 |
| Structured GSM8K | addition | 140/222 (63.1%) | 195/222 (87.8%) | 195/222 | 140/195 |
| Structured GSM8K | addition, positive | 140/222 (63.1%) | 195/222 (87.8%) | 195/222 | 140/195 |
| Structured GSM8K | all | 317/600 (52.8%) | 520/600 (86.7%) | 520/600 | 313/520 |
| Structured GSM8K | compound | 15/39 (38.5%) | 34/39 (87.2%) | 34/39 | 15/34 |
| Structured GSM8K | compound, negative | 0/3 (0.0%) | 3/3 (100.0%) | 3/3 | 0/3 |
| Structured GSM8K | compound, positive | 15/36 (41.7%) | 31/36 (86.1%) | 31/36 | 15/31 |
| Structured GSM8K | multiplication | 61/129 (47.3%) | 106/129 (82.2%) | 106/129 | 57/106 |
| Structured GSM8K | multiplication, positive | 59/126 (46.8%) | 103/126 (81.7%) | 103/126 | 55/103 |
| Structured GSM8K | multiplication, zero | 2/3 (66.7%) | 3/3 (100.0%) | 3/3 | 2/3 |
| Structured GSM8K | negative | 17/75 (22.7%) | 69/75 (92.0%) | 69/75 | 17/69 |
| Structured GSM8K | positive | 296/519 (57.0%) | 445/519 (85.7%) | 445/519 | 292/445 |
| Structured GSM8K | subtraction | 101/210 (48.1%) | 185/210 (88.1%) | 185/210 | 101/185 |
| Structured GSM8K | subtraction, negative | 17/72 (23.6%) | 66/72 (91.7%) | 66/72 | 17/66 |
| Structured GSM8K | subtraction, positive | 82/135 (60.7%) | 116/135 (85.9%) | 116/135 | 82/116 |
| Structured GSM8K | subtraction, zero | 2/3 (66.7%) | 3/3 (100.0%) | 3/3 | 2/3 |
| Structured GSM8K | zero | 4/6 (66.7%) | 6/6 (100.0%) | 6/6 | 4/6 |
| Direct MetaMathQA | addition | 138/222 (62.2%) | 198/222 (89.2%) | 198/222 | 136/198 |
| Direct MetaMathQA | addition, positive | 138/222 (62.2%) | 198/222 (89.2%) | 198/222 | 136/198 |
| Direct MetaMathQA | all | 301/600 (50.2%) | 504/600 (84.0%) | 504/600 | 294/504 |
| Direct MetaMathQA | compound | 9/39 (23.1%) | 33/39 (84.6%) | 33/39 | 8/33 |
| Direct MetaMathQA | compound, negative | 0/3 (0.0%) | 2/3 (66.7%) | 2/3 | 0/2 |
| Direct MetaMathQA | compound, positive | 9/36 (25.0%) | 31/36 (86.1%) | 31/36 | 8/31 |
| Direct MetaMathQA | multiplication | 58/129 (45.0%) | 105/129 (81.4%) | 105/129 | 55/105 |
| Direct MetaMathQA | multiplication, positive | 56/126 (44.4%) | 103/126 (81.7%) | 103/126 | 53/103 |
| Direct MetaMathQA | multiplication, zero | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 | 2/2 |
| Direct MetaMathQA | negative | 18/75 (24.0%) | 60/75 (80.0%) | 60/75 | 18/60 |
| Direct MetaMathQA | positive | 279/519 (53.8%) | 440/519 (84.8%) | 440/519 | 272/440 |
| Direct MetaMathQA | subtraction | 96/210 (45.7%) | 168/210 (80.0%) | 168/210 | 95/168 |
| Direct MetaMathQA | subtraction, negative | 18/72 (25.0%) | 58/72 (80.6%) | 58/72 | 18/58 |
| Direct MetaMathQA | subtraction, positive | 76/135 (56.3%) | 108/135 (80.0%) | 108/135 | 75/108 |
| Direct MetaMathQA | subtraction, zero | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 | 2/2 |
| Direct MetaMathQA | zero | 4/6 (66.7%) | 4/6 (66.7%) | 4/6 | 4/4 |

## Checkpoint evidence

| Run | Overall | Arithmetic | Called | Selected target share | Total training FLOPs |
|---|---:|---:|---:|---:|---:|
| c-s1-75 | 40.97% | 58.00% | 165/200 | 0.00% | 2.997140529630e+18 |
| c-s2-75 | 39.66% | 57.00% | 156/200 | 0.00% | 2.997140529630e+18 |
| c-s42-75 | 41.07% | 55.00% | 155/200 | 0.00% | 2.997140529630e+18 |
| g-s1-75 | 35.38% | 38.50% | 163/200 | 0.85% | 2.997140529630e+18 |
| g-s2-75 | 40.80% | 71.00% | 179/200 | 0.94% | 2.997140529630e+18 |
| g-s42-75 | 36.95% | 49.00% | 178/200 | 0.94% | 2.997140529630e+18 |
| m-s1-75 | 35.92% | 42.50% | 160/200 | 1.41% | 2.997140529630e+18 |
| m-s2-75 | 39.71% | 70.00% | 174/200 | 1.62% | 2.997140529630e+18 |
| m-s42-75 | 34.49% | 38.00% | 170/200 | 1.55% | 2.997140529630e+18 |
| c-s1-50 | 35.95% | 46.00% | 142/200 | 0.00% | 2.994339987181e+18 |
| c-s2-50 | 41.25% | 57.50% | 155/200 | 0.00% | 2.994339987181e+18 |
| c-s42-50 | 37.76% | 45.00% | 162/200 | 0.00% | 2.994339987181e+18 |
| g-s1-50 | 33.90% | 37.00% | 149/200 | 0.84% | 2.994339987181e+18 |
| g-s2-50 | 40.53% | 57.00% | 160/200 | 0.90% | 2.994339987181e+18 |
| g-s42-50 | 36.98% | 43.00% | 174/200 | 0.99% | 2.994339987181e+18 |
| m-s1-50 | 34.21% | 40.50% | 162/200 | 1.39% | 2.994339987181e+18 |
| m-s2-50 | 40.89% | 58.00% | 154/200 | 1.57% | 2.994339987181e+18 |
| m-s42-50 | 35.72% | 42.50% | 162/200 | 1.64% | 2.994339987181e+18 |
| c-s1-100 | 34.39% | 38.50% | 146/200 | 0.00% | 2.999941072080e+18 |
| c-s2-100 | 38.54% | 53.50% | 171/200 | 0.00% | 2.999941072080e+18 |
| c-s42-100 | 40.42% | 61.00% | 169/200 | 0.00% | 2.999941072080e+18 |
| g-s1-100 | 32.50% | 33.00% | 146/200 | 0.87% | 2.999941072080e+18 |
| g-s2-100 | 41.30% | 66.50% | 174/200 | 0.90% | 2.999941072080e+18 |
| g-s42-100 | 39.90% | 60.00% | 176/200 | 0.93% | 2.999941072080e+18 |
| m-s1-100 | 33.10% | 28.00% | 150/200 | 1.46% | 2.999941072080e+18 |
| m-s2-100 | 38.14% | 55.50% | 144/200 | 1.53% | 2.999941072080e+18 |
| m-s42-100 | 38.06% | 51.50% | 165/200 | 1.52% | 2.999941072080e+18 |
