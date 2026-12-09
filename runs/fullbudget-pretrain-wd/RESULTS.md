# W2c · matched-warmdown FineWeb control

The new FineWeb d12 base averaged **23.1007%** across sl192 seeds 1, 2 and 42. Reducing warmdown from 0.65 to 0.25 changed the FineWeb score by **-1.178 pp**. At warmdown 0.25, switching from FineWeb to the 20/40/40 mixture changed the score by **+6.021 pp**.

## Official public validation

| Base | SFT seed | Official | Arithmetic | GSM8K easy | Python math | MBPP easy |
|---|---:|---:|---:|---:|---:|---:|
| FineWeb wd0.65 | 1 | 22.6471% | 13.0000% | 21.0884% | 56.5000% | 0.0000% |
| FineWeb wd0.65 | 2 | 23.3929% | 5.5000% | 28.5714% | 59.5000% | 0.0000% |
| FineWeb wd0.65 | 42 | 26.7969% | 16.5000% | 24.4898% | 64.0000% | 2.1978% |
| **FineWeb wd0.65** | **Mean** | **24.2790%** | **11.6667%** | **24.7166%** | **60.0000%** | **0.7326%** |
| FineWeb wd0.25 | 1 | 22.8420% | 8.0000% | 25.1701% | 56.0000% | 2.1978% |
| FineWeb wd0.25 | 2 | 23.2577% | 10.0000% | 26.5306% | 56.5000% | 0.0000% |
| FineWeb wd0.25 | 42 | 23.2024% | 8.0000% | 27.2109% | 56.5000% | 1.0989% |
| **FineWeb wd0.25** | **Mean** | **23.1007%** | **8.6667%** | **26.3039%** | **56.3333%** | **1.0989%** |
| Mixed wd0.25 | 1 | 27.7578% | 12.5000% | 33.3333% | 63.0000% | 2.1978% |
| Mixed wd0.25 | 2 | 29.9424% | 19.0000% | 31.9728% | 65.5000% | 3.2967% |
| Mixed wd0.25 | 42 | 29.6663% | 18.0000% | 35.3741% | 56.5000% | 8.7912% |
| **Mixed wd0.25** | **Mean** | **29.1222%** | **16.5000%** | **33.5601%** | **61.6667%** | **4.7619%** |

| Comparison | Metric | Mean delta (pp) | Paired-item 95% interval (pp) | Paired-SFT-seed 95% interval (pp) |
|---|---|---:|---:|---:|
| FineWeb wd0.25 − FineWeb wd0.65 | Official | -1.178 | [-2.977, +0.657] | [-6.392, +4.036] |
| FineWeb wd0.25 − FineWeb wd0.65 | Arithmetic | -3.000 | [-6.333, +0.500] | [-19.710, +13.710] |
| FineWeb wd0.25 − FineWeb wd0.65 | GSM8K easy | +1.587 | [-3.175, +6.349] | [-6.399, +9.573] |
| FineWeb wd0.25 − FineWeb wd0.65 | Python math | -3.667 | [-7.667, +0.333] | [-12.479, +5.145] |
| FineWeb wd0.25 − FineWeb wd0.65 | MBPP easy | +0.366 | [-0.733, +1.832] | [-3.804, +4.536] |
| Mixed wd0.25 − FineWeb wd0.25 | Official | +6.021 | [+4.088, +7.976] | [+3.627, +8.416] |
| Mixed wd0.25 − FineWeb wd0.25 | Arithmetic | +7.833 | [+4.167, +11.500] | [+0.555, +15.111] |
| Mixed wd0.25 − FineWeb wd0.25 | GSM8K easy | +7.256 | [+2.041, +12.472] | [+3.354, +11.159] |
| Mixed wd0.25 − FineWeb wd0.25 | Python math | +5.333 | [+1.500, +9.167] | [-6.406, +17.073] |
| Mixed wd0.25 − FineWeb wd0.25 | MBPP easy | +3.663 | [+1.099, +6.593] | [-5.924, +13.250] |
| Mixed wd0.25 − FineWeb wd0.65 | Official | +4.843 | [+2.921, +6.766] | [+0.236, +9.450] |
| Mixed wd0.25 − FineWeb wd0.65 | Arithmetic | +4.833 | [+1.167, +8.500] | [-13.976, +23.643] |
| Mixed wd0.25 − FineWeb wd0.65 | GSM8K easy | +8.844 | [+4.082, +13.605] | [-2.986, +20.673] |
| Mixed wd0.25 − FineWeb wd0.65 | Python math | +1.667 | [-2.167, +5.333] | [-18.064, +21.397] |
| Mixed wd0.25 − FineWeb wd0.65 | MBPP easy | +4.029 | [+1.465, +6.960] | [-1.653, +9.712] |

The paired-item interval resamples IDs within each subset for 20,000 draws with SFT seeds held fixed. The paired-SFT-seed interval uses Student t with two degrees of freedom on the three matched seed differences, with validation items held fixed. Both describe variation conditional on one pretrained base per recipe.

The three bases have the same architecture, initialization seed, tokenizer, 6,977 updates, 512×1,024 batch and pretraining FLOPs. The new FineWeb run matches every saved training argument of the mixed run except the mixture. The FineWeb warmdown comparison changes the warmdown ratio and saves intermediate checkpoints in the new run. The warmdown and matched-mixture deltas add to the original combined delta for these checkpoints.

## Held-out BPB

| Source | Scored text positions | Target bytes | FineWeb wd0.65 | FineWeb wd0.25 | Mixed wd0.25 |
|---|---:|---:|---:|---:|---:|
| fineweb | 1,318,961 | 5,924,190 | 1.183108 | 1.156445 | 1.210565 |
| finemath_fullbudget | 3,116,081 | 9,799,897 | 1.697649 | 1.653172 | 0.971863 |
| codeparrot_fullbudget | 9,344,049 | 19,308,528 | 1.908181 | 1.822229 | 0.865955 |

The new base used the W2b scorer and its three pretraining validation splits. All three source receipts match W2b's ordered window SHA-256, position counts, target-byte denominators and source fingerprints.

## Execution and artifacts

All three new SFT runs executed 871 sl192 updates and each used **2.896976335106212e+18** total training FLOPs. The pretraining run retained seven checkpoints and 28 optimizer shards.

| Stage | Slurm task | Elapsed |
|---|---|---:|
| Pretraining | `5230906` | 01:57:55 |
| SFT seed 1 | `5230907_0` | 00:14:37 |
| SFT seed 2 | `5230907_1` | 00:15:09 |
| SFT seed 42 | `5230907_2` | 00:15:04 |
| Held-out BPB | `5230907_3` | 00:01:18 |

Kuma artifacts are under `/scratch/bche/cs433-fullbudget-pretrain-wd-a5c7c4a`. The base is `nanochat/base_checkpoints/d12/model_006977.pt`. Final SFT checkpoints are `seed-{1,2,42}/nanochat/chatsft_checkpoints/seed-{1,2,42}/model_000871.pt` with matching seed numbers in both path components. The worktree preserves [Slurm receipts](evidence/job-receipts.psv), [base metadata](evidence/base-verified.json), [BPB windows and scores](evidence/heldout-bpb.json), and the three new evaluations, predictions and analyses under `evidence/`.
