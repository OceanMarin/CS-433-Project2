# W28b replication of the W2 d14 parent SFT changes

**Pending.** Kuma array `5238352` repeats the SL256 parent arm and tests whether combining it with the shorter learning-rate horizon improves the final tail. The primary endpoint is the three-seed official validation mean at tail 75. [W28 results](../sft-parent-d14/RESULTS.md)

## Design

| Parent arm | Sequence length × optimizer batch | Microbatch sequences | LR horizon |
|---|---:|---:|---:|
| Control | 192 × 512 | 32 | 2,220 |
| SL256 | 256 × 384 | 24 | 2,220 |
| Stacked | 256 × 384 | 24 | 1,416 |

All nine lineages start with the frozen W2 d14 weights at pretraining update 4,737. The fixed parent mixture is `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` and each parent gets 1,416 updates, LR fraction 0.8 and a fresh optimizer. The geometry holds positions fixed at 98,304 per update and 6,144 per microbatch. The three arms share the unchanged final tail at 192 positions with mixture `gsm8k:16,mbpp:8,tinygsm:0.125`, a fresh optimizer and LR fraction 0.4 for 100 updates on a 150-update schedule.

Each arm uses SFT seeds 1, 2 and 42 in fresh jobs. The official solver scores tail updates 50, 75 and 100 on 638 validation items. Tail update 25 is saved for the separately budgeted W25 RL experiment. W28b's training contains no RL.

## Provenance and compute

Scratch root is `/scratch/bche/cs433-sft-parent-d14b-w28b`. The array uses task index `3 * seed_index + arm_index` with the table's arm order and seed order 1, 2, 42. Each task requests one L40S.

Slurm accepted array `5238352` after the CPU preflight and scheduler submission check passed. At 18:00 CET on December 8, 2026, tasks 0–3 were running and tasks 4–8 were queued under the array concurrency limit. The first four logs showed parent training underway.

Below, `<root>` is this scratch root, `<arm>` is `control`, `sl256`, or `stacked`, and `<seed>` is `1`, `2`, or `42`.

- Parent weights and metadata are in `<root>/nanochat/chatsft_checkpoints/<arm>-parent-s<seed>/{model,meta}_001416`, with `.pt` and `.json` extensions respectively.
- Tail weights and metadata are in `<root>/nanochat/chatsft_checkpoints/<arm>-s<seed>/` with stems `model_000025` and `meta_000025` for W25, and corresponding files for tail 50, 75 and 100.
- Each task writes `<root>/results/<arm>-s<seed>.tail25-ready` after training the tail and verifying the tail-25 weights and ledger.

| Checkpoint | Exact cumulative training FLOPs |
|---|---:|
| Parent | 2,988,738,902,281,420,800 |
| Tail 25 | 2,991,539,444,731,084,800 |
| Tail 50 | 2,994,339,987,180,748,800 |
| Tail 75 | 2,997,140,529,630,412,800 |
| Tail 100 | 2,999,941,072,080,076,800 |

Tail 25 leaves 8,460,555,268,915,200 FLOPs before the strict ceiling of 3e18. The preflight derives the table with the pinned model's `estimate_flops()`; collection verifies the saved checkpoint ledgers.

## Collection

```sh
ssh kuma 'bash /scratch/bche/cs433-sft-parent-d14b-w28b/runner/collect.sh'
```

After all nine tasks complete, export the verified catalog payload and paired stacking contrasts on Kuma.

```sh
ssh kuma 'r=/scratch/bche/cs433-sft-parent-d14b-w28b; source "$r/runner/setup.sh"; "$python" "$runner/export.py" "$r" "$final" "$r/w28b-catalog.tar.gz"'
```
