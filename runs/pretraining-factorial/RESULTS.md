# CS-433 pretraining substitution results

Each factor replaces 40 percentage points of FineWeb with the named source. All arms use the same tokenizer, 2,457-step d12 pretraining recipe, and frozen 147-step optimizer-warm-start SFT diagnostic.

| FineWeb / FineMath / CodeParrot | Official base | Official fixed SFT | Shared FineWeb BPB | Own-mixture BPB | Slurm tasks |
|---|---:|---:|---:|---:|---|
| 100/0/0 | 1.0102% | 9.6600% | 1.007629 | 1.007628 | 5184157_147 and 5221211_2 |
| 60/40/0 | 0.9303% | 11.3402% | 1.029584 | 0.982734 | 5225114_0 |
| 60/0/40 | 1.1803% | 10.8403% | 1.020624 | 1.002199 | 5225114_1 |
| 20/40/40 | 1.2602% | 10.9246% | 1.075782 | 0.890207 | 5221211_1 |

| Contrast | Base score pp (95% CI) | Fixed-SFT score pp (95% CI) | Shared FineWeb BPB difference |
|---|---:|---:|---:|
| FineMath at 0% CodeParrot | -0.080 [-1.135, +0.975] | +1.680 [-1.025, +4.410] | +0.021955 |
| FineMath at 40% CodeParrot | +0.080 [-0.930, +1.090] | +0.084 [-2.760, +2.958] | +0.055158 |
| CodeParrot at 0% FineMath | +0.170 [-0.795, +1.135] | +1.180 [-1.531, +3.900] | +0.012995 |
| CodeParrot at 40% FineMath | +0.330 [-0.635, +1.295] | -0.416 [-3.346, +2.560] | +0.046198 |
| FineMath × CodeParrot interaction | +0.160 [-1.236, +1.580] | -1.596 [-5.531, +2.404] | +0.033203 |

The interaction is the joint replacement's score minus the sum of the two single replacements' scores plus the FineWeb control. Intervals resample the same validation item jointly across all four arms within each equally weighted official subset. The 20,000 resamples quantify item uncertainty conditional on the four trained checkpoints. Training-seed variability remains unmeasured.

Own-mixture BPB uses a different distribution for each arm. Shared FineWeb BPB comes from the same held-out source, 80 batches per rank, four ranks, and 10,485,760 token positions. BPB contrasts are point estimates.

The verified ledger per arm records `9.968570500739236e17` pretraining FLOPs and `5.964102008989286e16` SFT FLOPs, for `1.0564980701638164e18` training FLOPs in total. Per-item predictions, split scores, stage ledgers, and sampling snapshots are in the runner directory.

The two new arms are under `/scratch/bche/cs433-pretraining-factorial-a5c7c4a/<arm>/`. For each arm, `base_checkpoints/d12/` preserves `model_002457.pt`, `meta_002457.json`, and all four `optim_002457_rank*.pt` shards. The matching SFT model is in `chatsft_checkpoints/d12/`. The runner records checksum verification and Slurm receipts.
