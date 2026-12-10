# W50 seed-123 SFT extension

**Pending.** W38's strict `stack512-short` on the seed-123 W2-mixture base averaged 44.96% at tail 75 and 45.40% at tail 100 across seeds 1, 2, 42. Its best single checkpoint scored 48.60% at seed 42, tail 100. The extension measures how much of that gain persists on seeds 3, 4, 5. W44's low-dose arm adds complete Magicoder Python solutions to the parent. Same-parent uniform soups test whether averaging tail data orders reduces tail-specific variation. [W38](../sft-redesign/RESULTS.md) · [W44](../magicoder-confirm/RESULTS.md) · [W41](../weight-averaging/RESULTS.md)

## Preregistered design

- Extend W38 `stack512-short` with seeds 3, 4, 5. The parent uses 512 positions, microbatch 12, batch 192, 1,416 updates on a 1,416-update horizon, LR fraction 0.8, and `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The original W38 512-position complete-row and boundary-isolation code is reused byte for byte. The unchanged 192-position tail uses batch 512, microbatch 32, mixture `gsm8k:16,mbpp:8,tinygsm:0.125`, 150-update horizon, LR fraction 0.4 and component LRs 0.3/0.008/0.02. It saves all four checkpoints through update 100.
- Extend W44 low with the same three seeds. It changes the parent mixture by adding `magicoder:5` using the W44 pool. The runner retains W44's labels, result filenames, and item IDs for pooling. Reuse W44's completed seed-123 jobs `5251233_6–8` for seeds 1, 2, 42.
- For each of the six W38-style parents, train two additional 25-update tails with order seeds `1000+s` and `2000+s`, using W41's fixed Torch seed 42 for these branches. Uniformly average the original tail-25 checkpoint and the first additional tail for `tails2`; include both additional tails for `tails3`. The soup runner uses W41's float64 accumulation and checkpoint-stage union. Both candidates charge the base, the shared parent, and every independent 25-update ingredient. The original trajectory's separately evaluated continuation from updates 26 through 100 occurs after the ingredient checkpoint.
- Add three strict `stacked` controls on s123 for seeds 3, 4, 5. W42's new-seed runs use W2 seed 42. The matched s123 reference follows W38's 256-position `stacked` recipe and W42's four-endpoint evaluation, with W38 s123 jobs `5244028_6–8` as the historical half.
- Defer optional `rich512` while the partition is busy. The required extensions, paired controls, and soups take priority.

The primary endpoints are **tail 75** for `stack512-short` and Magicoder low and **tail 25** for the soups. Evaluate the official 638 items with equal subset weights. Report the six-seed means and both three-seed panels, with seed t intervals, paired seed t intervals, and 20,000 paired stratified item-bootstrap resamples against `stacked`. Use the same resampled item IDs across all pairs in each subset. Also compare Magicoder low at tail 75 and both soups at tail 25 with their matched `stack512-short` references. Any validation-selected peak across the four checkpoints is reported separately from the fixed endpoints.

## Exact FLOPs per scored lineage

The base is `d14-check/d14-20-40-40-s123` at update 4,737 with SHA-256 `42489e9f2bcd433932301137f7b72c4d0dc00b4c8d0071671ba0948b8400256d`. It charges 2,830,116,177,932,451,840 FLOPs, each parent charges 158,622,724,348,968,960, and each 25 tail updates add 2,800,542,449,664,000. The runner checks exact integer stage sums against the 3e18 ceiling.

| Checkpoint | Total FLOPs |
|---|---:|
| Single trajectory, tail 25 | 2,991,539,444,731,084,800 |
| Single trajectory, tail 50 | 2,994,339,987,180,748,800 |
| Single trajectory, tail 75 | 2,997,140,529,630,412,800 |
| Single trajectory, tail 100 | 2,999,941,072,080,076,800 |
| tails2, two independent 25-update tails | 2,994,339,987,180,748,800 |
| tails3, three independent 25-update tails | 2,997,140,529,630,412,800 |

## Kuma provenance

Scratch root is `/scratch/bche/cs433-s123-push-d88fbf3-w50`. New scored weights and metadata are hard-linked with adjacent SHA-256 receipts under `/scratch/bche/results/checkpoints/sft/s123-push/`.

| Kuma job | Array slots | Work in seed order | Time limit |
|---|---|---|---:|
| `5263940` | `0–8%6` | Short at 0–2, Magicoder low at 3–5, stacked at 6–8, each ordered 3, 4, 5 | 2 hours |
| `5263942` | `3–5%6` | Soups and archived tail-25 evaluations, ordered 1, 2, 42 | 50 minutes |
| `5263944` | `0–2%6` | Soups ordered 3, 4, 5, with matching-slot `aftercorr:5263940` | 40 minutes |

All jobs use one L40S per task under `cs-433`, `academic`, with eight CPU cores and 40 GiB memory. CPU preflight verified the frozen weight SHA-256, exact ledger, model FLOP estimate, staged historical source checksums, training recipes and strict-mode receipts for the reused lineages, and historical official scores and item IDs. Slurm accepted the three dry runs and live submissions. At 13:43 CET on December 10, fresh SFT and early soups were pending on priority, with live estimates of 16:39 and 16:24 CET, respectively. Late soups were pending on their array dependency.

Expected execution after allocation is roughly 10–20 minutes for a soup task with an existing parent and 40–50 minutes for a full SFT task. The existing-parent soup tranche can finish first. Each new-parent soup is released by the matching full `stack512-short` array task. Partition availability can change the finish order.

## Pending results

W50 GPU results and checkpoint publication are pending. The collector smoke test reproduced W38's 44.96% `stack512-short` and 38.93% `stacked` means at tail 75 on seeds 1, 2, 42. The completed W44 s123 low-arm jobs scored 42.42% at the same endpoint. Against the W38 `stack512-short` reference, the unrounded difference was −2.53 pp (paired item 95% CI [−4.79, −0.25], paired seed 95% CI [−14.13, +9.06]). W44 low's historical validation-selected peak mean was 44.96% at tail 25. The three prospective seeds remain pending for both recipes.

## Reproduction and collection

Stage the shell scripts and `report.py` in the new scratch root's `runner/`. Run `bash runner/prepare.sh` and `bash runner/submit.sh`. The collector writes `results.md` and `jobs.psv` in the W50 scratch root.

```powershell
ssh kuma 'bash /scratch/bche/cs433-s123-push-d88fbf3-w50/runner/collect.sh'
```
