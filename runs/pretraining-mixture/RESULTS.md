# CS-433 pretraining mixture results

Both mixtures raised the point estimate after the fixed 147-step SFT diagnostic. The 20/40/40 arm scored 10.92%, followed by 50/30/20 at 10.70% and FineWeb at 9.66%. Each paired 95% interval for a difference between runs included zero. The archived FineWeb model had the lowest bits per byte on the shared FineWeb held-out sample.

| FineWeb / FineMath / CodeParrot | Official base | Official fixed SFT | FineWeb BPB | Own-mixture BPB | Slurm task |
|---|---:|---:|---:|---:|---|
| 100/0/0 | 1.0102% | 9.6600% | 1.007629 | 1.007628 | `5221211_2` base replay, `5184157_147` historical training and SFT evaluation |
| 50/30/20 | 0.7602% | 10.6992% | 1.033157 | 0.981997 | `5221211_0` |
| 20/40/40 | 1.2602% | 10.9246% | 1.075782 | 0.890207 | `5221211_1` |

Own-mixture BPB uses a different held-out distribution in each row. The FineWeb BPB replay used the same split and 10,485,760 token positions with four ranks and device batch 32 for all three checkpoints. The FineWeb control replay reproduced its historical final BPB within `3.1e-7`.

| Comparison | Base difference in percentage points (paired 95% CI) | Fixed-SFT difference in percentage points (paired 95% CI) |
|---|---:|---:|
| 50/30/20 minus FineWeb | −0.250 [−1.135, +0.635] | +1.039 [−1.586, +3.680] |
| 20/40/40 minus FineWeb | +0.250 [−0.760, +1.260] | +1.265 [−1.531, +4.035] |
| 20/40/40 minus 50/30/20 | +0.500 [−0.385, +1.430] | +0.225 [−2.669, +3.100] |

The intervals use 20,000 paired resamples within the four equally weighted official subsets. They reflect item uncertainty on 638 public validation problems given these checkpoints. Training-seed variability remains unmeasured.

| Fixed-SFT arm | Arithmetic (200) | GSM8K Easy (147) | Python Math (200) | MBPP Easy (91) |
|---|---:|---:|---:|---:|
| FineWeb | 3 | 8 | 59 | 2 |
| 50/30/20 | 3 | 5 | 67 | 4 |
| 20/40/40 | 7 | 10 | 58 | 4 |

Each arm used 2,457 d12 pretraining steps for `9.968570500739236e17` FLOPs and 147 optimizer-warm-start SFT steps for `5.964102008989286e16` FLOPs. The final ledger total was `1.0564980701638164e18` FLOPs per trained model. All six evaluations retained 638 keyed predictions and the same solver configuration. The shared course data build used five FineMath shards and four CodeParrot shards. At the final rank-zero snapshot, the 20/40/40 loader had entered its second epoch on FineMath and CodeParrot. The 50/30/20 loader was in its first epoch on all three sources.

All four new Slurm tasks exited with `0:0`. Data preparation job `5221209` took 7m 16s. Array tasks `_0`, `_1`, and `_2` took 47m 43s, 48m 21s, and 1m 21s respectively. The three array tasks used four L40S GPUs each.

## Artifacts on Kuma

- Work index and Slurm logs are at `/work/cs-433/team_test/bche/pretraining-mixture-a5c7c4a/`. The course fileset rejected writes at quota, so the index links to scratch for the full directory trees.
- English runners, source manifests, `fingerprints.json`, `comparison.json`, `job-receipts.psv`, and `results.sha256` are under `/scratch/bche/cs433-pretraining-mixture-a5c7c4a/runner/`. The `<arm>/` links lead to evaluation summaries, prediction files, ledgers, and checkpoint metadata.
- Both new base checkpoints are at `/scratch/bche/cs433-pretraining-mixture-a5c7c4a/<arm>/base_checkpoints/d12/model_002457.pt` for `<arm>` equal to `50-30-20` or `20-40-40`. The matching SFT weights are under `<arm>/chatsft_checkpoints/d12/model_000147.pt`. `checkpoints.sha256` verifies the model files and their checkpoint metadata.
