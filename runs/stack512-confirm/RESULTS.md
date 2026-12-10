# W42 stack512 confirmation

**Pending six-seed confirmation.** W38 measured +1.37 percentage points on W2 (item 95% CI [−0.64, +3.39]) and +1.70 on the seed-123 base ([−0.48, +3.85]) at tail 75. Complete 512-position rows preserve longer solutions and the W38 boundary adapter isolates packed conversations. The W42 comparison tests the deployed arm as a recipe, including its parent LR horizon. [W38](../sft-redesign/RESULTS.md)

## Design and decision rule

Both W42 arms start from the frozen W2 d14 checkpoint at pretraining update 4,737, with SFT seeds **1, 2, 42, 3, 4, and 5**. Each parent runs 1,416 updates with LR fraction 0.8, a fresh optimizer, and the frozen catalog mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`.

| Parent | Positions per row | Batch | Microbatch | LR horizon | Row treatment |
|---|---:|---:|---:|---:|---|
| stacked | 256 | 384 | 24 | 1,416 | W34 best-fit packing with row clipping |
| stack512 | 512 | 192 | 12 | 2,220 | W38 complete-row selection and packed-conversation isolation |

W38's `stack512-short` arm used a 1,416-update horizon. W42 uses the exact flags of W38's `stack512` arm. Both W42 parents use 98,304 positions per update and 6,144 per microbatch. The full W34 tail uses 192 positions, batch 512, microbatch 32, `gsm8k:16,mbpp:8,tinygsm:0.125`, horizon 150, LR fraction 0.4, and component LRs 0.3, 0.008, and 0.02 for embeddings, unembeddings, and matrices. Each tail starts a fresh optimizer, trains 100 updates and saves every 25. Training uses one NVIDIA L40S, driver 560.35.03, strict W27 deterministic mode and math SDPA, with both arms on the pinned Python 3.10.22, PyTorch 2.9.1+cu128, CUDA 12.8 stack. [W34](../reliability-gate/RESULTS.md) · [W27](../deterministic-training/RESULTS.md)

**Tail 25 is primary. Tail 75 is the W38 replication endpoint.** Report the four official subset accuracies, their equally weighted mean, and sample SD across seeds for both arms at tails 25, 50, 75, and 100. Pair seeds and validation IDs. Use 20,000 paired item resamples stratified by subset with the same resampled IDs across seed pairs, and paired t intervals on seed-level overall differences. Report the original three W2 seeds and the six-seed panel. Report each arm's validation-selected peak over all four endpoints separately, taking the earliest update if scores tie.

Adopt stack512 if the six-seed item interval's lower limit is above zero at tail 25 or 75, or if both six-seed point estimates are positive and the pooled tail-75 point estimate is positive. The pooled estimate weights the two frozen bases equally. The W2 contribution is the six unique pairs, including the W38 W2 pairs once. The seed-123 contribution is the three matched W38 pairs. Its item interval conditions on these bases.

## Strict FLOP ledger

The W38 preflight used the frozen model's `estimate_flops()` of **1,139,543,640** FLOPs per position. Both arms inherit **2,830,116,177,932,451,840** pretraining FLOPs and charge **158,622,724,348,968,960** parent FLOPs. The budgets below apply to each seed. The realized ledger must match the expected inherited chain, stage tokens and FLOPs, and zero RL and model-based data-selection compute.

| Tail updates | Tail FLOPs | stacked total | stack512 total |
|---:|---:|---:|---:|
| 25 | 2,800,542,449,664,000 | 2,991,539,444,731,084,800 | 2,991,539,444,731,084,800 |
| 50 | 5,601,084,899,328,000 | 2,994,339,987,180,748,800 | 2,994,339,987,180,748,800 |
| 75 | 8,401,627,348,992,000 | 2,997,140,529,630,412,800 | 2,997,140,529,630,412,800 |
| 100 | 11,202,169,798,656,000 | 2,999,941,072,080,076,800 | 2,999,941,072,080,076,800 |

## Reuse and submission

W38 supplies both strict W2 parents and all four saved tail checkpoints for seeds 1, 2 and 42. The archived official outputs at tails 50, 75 and 100 are reused. W42 evaluates the saved tail-25 weights. The source arrays are `5244026_0–2` for stacked and `5243628_3–5` for stack512. The historical seed-123 pooling inputs come from `5244028_6–8` and `5243628_18–20`, respectively. W34's lineages used default mode. W42 trains both arms afresh on seeds 3, 4 and 5.

The scratch root is `/scratch/bche/cs433-stack512-confirm-w42-bfcd01`. The archived source roots are `/scratch/bche/cs433-sft-redesign-e4c296a-w38` and `/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38`.

The frozen W2 weights at `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14/model_004737.pt` have SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`.

| Kuma array | Work | Seed order | Concurrency | Time limit |
|---|---|---|---:|---:|
| `5251135_[0-5%3]` | Fresh parents, full tails and all four official evaluations | 3, 4, 5 | 3 | 2 hours |
| `5251137_[0-5%2]` | Official tail-25 evaluations of saved W38 weights and checkpoint publication | 1, 2, 42 | 2 | 20 minutes |

Each array uses two slots per seed, with stacked followed by stack512. CPU preflight verified the source and input SHA-256 manifests, lineage metadata, strict runtime receipts, GPU and driver logs, and official evaluation results at three endpoints for all twelve W38 lineages on W2 and seed 123. Both arrays passed `sbatch --test-only` and were pending on priority at the first live check. Allow roughly 40–50 minutes per fresh task once allocated, or 80–100 minutes across two waves if three GPUs are available. The evaluation-only tasks should take a few minutes per allocation. Calendar completion depends on the queue.

At 21:26 CET on December 9, fresh tasks `5251135_0–2` had logged parent updates and their strict runtime receipts matched W38. Tasks `5251135_3–5` were queued. Eval tasks `5251137_0–2` exited `0:0` and published 12 checkpoint directories. A separate check confirmed the stacked seed-1 tail-25 model shares the source inode and passed `sha256sum -c`, with model digest `069bfe5ff789a7977a528f3aa8c203bd04fca2fcfe57ad23bbcce91546fc0c1a`.

## Pending results

The six-seed comparisons, validation-selected peaks, and final checkpoint publication await W42 job completion. Each GPU task verifies the saved lineage and official evaluations, then hard-links the model weights and checkpoint metadata at every requested tail step into `/scratch/bche/results/checkpoints/sft/stack512-confirm/<arm>-s<seed>-t<step>/` and writes the adjacent `SHA256SUMS`.

The collection smoke test reproduced the archived W38 W2 tail-75 means of 41.56% for stack512 and 40.20% for stacked. The unrounded change was +1.37 pp, with item 95% CI [−0.68, +3.41] under W42's bootstrap draws and seed 95% CI [−9.30, +12.03]. This result covers the three reused seeds. The six-seed result is pending.

## Reproduction and collection

Stage the runner in a fresh Kuma scratch root under `runner/`. Run `bash runner/prepare.sh` followed by `bash runner/submit.sh`. Collect the exact Slurm states, paired analyses, and archived checkpoint hashes with:

```powershell
ssh kuma 'bash /scratch/bche/cs433-stack512-confirm-w42-bfcd01/runner/collect.sh'
```

The collector writes `results.md` and `jobs.psv` in the scratch root and prints the report.
