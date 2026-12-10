# W50 seed-123 SFT extension

**Six-seed readout.** `stack512-short` averaged **43.92%** at tail 75 on the frozen s123 base, a **+6.26 pp** paired improvement over `stacked` (paired item 95% CI [+4.77, +7.76], paired seed 95% CI [+2.20, +10.31]). Magicoder low averaged **42.20%**, or **−1.72 pp** relative to `stack512-short` (item CI [−3.37, −0.10], seed CI [−5.19, +1.75]). At tail 25 the two-tail and three-tail soups averaged **46.65%** and **46.88%** versus **45.03%** for the original single tail.

**W50b finished.** Four-tail averaging reached **47.22%** on s123, **+2.19 pp** over its matched single tail (paired item 95% CI [+0.98, +3.39], paired seed 95% CI [−1.51, +5.90]). W2 four-tail averaging reached **42.70%**, **−0.10 pp** relative to its matched single tail (item CI [−1.23, +1.03], seed CI [−3.16, +2.96]).

W38's strict `stack512-short` on the seed-123 W2-mixture base averaged 44.96% at tail 75 and 45.40% at tail 100 across seeds 1, 2, 42. Its best single checkpoint scored 48.60% at seed 42, tail 100. The extension measures how much of that gain persists on seeds 3, 4, 5. W44's low-dose arm adds complete Magicoder Python solutions to the parent. Same-parent uniform soups test whether averaging tail data orders reduces tail-specific variation. [W38](../sft-redesign/RESULTS.md) · [W44](../magicoder-confirm/RESULTS.md) · [W41](../weight-averaging/RESULTS.md)

## Preregistered design

- Extend W38 `stack512-short` with seeds 3, 4, 5. The parent uses 512 positions, microbatch 12, batch 192, 1,416 updates on a 1,416-update horizon, LR fraction 0.8, and `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The original W38 512-position complete-row and boundary-isolation code is reused byte for byte. The unchanged 192-position tail uses batch 512, microbatch 32, mixture `gsm8k:16,mbpp:8,tinygsm:0.125`, 150-update horizon, LR fraction 0.4 and component LRs 0.3/0.008/0.02. It saves all four checkpoints through update 100.
- Extend W44 low with the same three seeds. It changes the parent mixture by adding `magicoder:5` using the W44 pool. The runner retains W44's labels, result filenames, and item IDs for pooling. Reuse W44's completed seed-123 jobs `5251233_6–8` for seeds 1, 2, 42.
- For each of the six W38-style parents, train two additional 25-update tails with order seeds `1000+s` and `2000+s`, using W41's fixed Torch seed 42 for these branches. Uniformly average the original tail-25 checkpoint and the first additional tail for `tails2`. Include both additional tails for `tails3`. The soup runner uses W41's float64 accumulation and checkpoint-stage union. Both candidates charge the base, the shared parent, and every independent 25-update ingredient. The original trajectory's separately evaluated continuation from updates 26 through 100 occurs after the ingredient checkpoint.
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

Early soup tasks `5263942_3` and `5263942_4` started at 14:22 CET, and `5263942_5` started at 14:30 CET. The first two tasks evaluated the archived tail-25 weights on all 638 items. Their first additional tails logged order seeds 1001 and 1002, strict deterministic algorithms, math SDPA, and FA3 disabled.

Fresh tasks `5263940_0–3` started between 14:48 and 14:51 CET. At 15:00 CET the three `stack512-short` parents had reached update 400 and the first Magicoder-low parent was at update 380. Slots 4–8 were pending on the QoS GPU limit, and the late soup tasks were pending on their matching parent tasks.

## First completed array

At 14:37 CET, all three tasks of `5263942` had completed with exit code `0:0` in 5:59 to 8:18 per allocation. The archive contained 30 checkpoint SHA-256 receipts. All six soup weights and metadata passed direct checksum readback and inode comparison against their sources.

| Tail-25 candidate | Seeds 1, 2, 42 (%) | Mean | Δ vs original short (pp) | Paired item 95% CI | Paired seed 95% CI | Δ vs stacked (pp) | Paired item 95% CI | Paired seed 95% CI |
|---|---|---:|---:|---|---|---:|---|---|
| tails2 | 48.32, 45.51, 49.11 | 47.65% | +2.38 | [+0.79, +4.00] | [−2.33, +7.09] | +3.78 | [+1.53, +6.05] | [−2.76, +10.31] |
| tails3 | 46.36, 47.38, 50.30 | 48.01% | +2.75 | [+1.17, +4.36] | [−3.79, +9.28] | +4.14 | [+1.94, +6.32] | [−5.49, +13.78] |

The three-tail soup's best single checkpoint scored 50.30% on seed 42 at tail 25. Arithmetic and Python Math accounted for most of the mean change against the original short recipe.

### Six-seed W50 soups

All three late tasks in `5263944` completed with exit code `0:0`. Across all six seeds, the stacked tail-25 baseline averaged **41.52%** and the matched single-tail short baseline averaged **45.03%**. The paired comparisons below use the same six seeds and validation items on each side.

| Candidate | Mean | Seed 95% CI | Δ vs short (pp) | Item 95% CI | Paired seed 95% CI | Δ vs stacked (pp) | Item 95% CI | Paired seed 95% CI |
|---|---:|---|---:|---|---|---:|---|---|
| tails2 | 46.65% | [44.24%, 49.07%] | +1.63 | [+0.48, +2.75] | [−1.11, +4.36] | +5.14 | [+3.51, +6.72] | [+2.18, +8.09] |
| tails3 | 46.88% | [44.53%, 49.24%] | +1.86 | [+0.67, +3.06] | [−0.87, +4.59] | +5.37 | [+3.78, +6.95] | [+2.19, +8.55] |

The third tail added +0.23 pp over the two-tail soup (paired item CI [−0.75, +1.19], paired seed CI [−1.28, +1.74]). Python Math increased from 64.50% on the single tail to 65.75% on tails2 and 67.67% on tails3. The paired item intervals for those changes were [−1.17, +3.67] and [+0.75, +5.67] pp, respectively. None of the six seeds lost five or more points on Python Math in either soup.

## Completed stack512-short arm

The three prospective short tasks `5263940_0–2` completed at 15:34–15:35 CET with exit code `0:0` and published all 12 scored checkpoints. The collector verified official predictions and the publication checks confirmed shared inodes for weights and metadata at all four checkpoints and SHA-256 readbacks for all three primary tail-75 weights and metadata files.

| Tail | Six-seed mean | Seed 95% CI | Historical mean, seeds 1/2/42 | Prospective mean, seeds 3/4/5 |
|---|---:|---|---:|---:|
| 25 | 45.03% | [41.24%, 48.81%] | 45.27% | 44.78% |
| 50 | 44.39% | [41.90%, 46.88%] | 45.30% | 43.47% |
| 75 | **43.92%** | [41.52%, 46.33%] | 44.96% | 42.89% |
| 100 | 43.63% | [40.50%, 46.75%] | 45.40% | 41.85% |

The prespecified tail-75 scores on new seeds 3, 4, and 5 were 42.33%, 41.51%, and 44.83%. The highest six-seed checkpoint mean over the four scored steps was 45.03% at tail 25.

## Completed W50 SFT comparison

All nine tasks in `5263940` completed with exit code `0:0` by 17:53 CET on December 10. The six-seed panel pools W38 and W44's first three seeds once each with the prospective results.

| Tail | Stacked overall | Short overall | Short Δ vs stacked (pp) | Paired item 95% CI | Paired seed 95% CI | Magicoder overall | Magicoder Δ vs stacked (pp) | Paired item 95% CI | Paired seed 95% CI |
|---:|---:|---:|---:|---|---|---:|---:|---|---|
| 25 | 41.52% | 45.03% | +3.51 | [+1.91, +5.08] | [−0.86, +7.88] | 45.45% | +3.93 | [+2.26, +5.63] | [−0.78, +8.65] |
| 50 | 38.70% | 44.39% | +5.69 | [+4.10, +7.25] | [+3.47, +7.90] | 43.01% | +4.31 | [+2.77, +5.88] | [+1.29, +7.34] |
| 75 | 37.67% | 43.92% | +6.26 | [+4.77, +7.76] | [+2.20, +10.31] | 42.20% | +4.53 | [+2.92, +6.16] | [+2.24, +6.83] |
| 100 | 37.96% | 43.63% | +5.66 | [+4.09, +7.19] | [+2.38, +8.95] | 43.29% | +5.32 | [+3.76, +6.95] | [+0.80, +9.85] |

At tail 75, Magicoder increased MBPP Easy from 5.68% to 6.41% relative to short, while Arithmetic went from 67.17% to 63.42% and Python Math from 63.50% to 61.33%. Tail 25 was the validation-selected peak for all three recipes.

### Python Math across tail updates

The table uses within-seed changes from tail 25. For short, the tail-75 mean changed by −1.00 pp and one seed dropped at least five points. Magicoder low and stacked each had three such declines at tail 75, and both of their paired item intervals lay below zero. At tail 100, the Magicoder mean was above its own tail-25 mean, so the earlier decline did not persist at the aggregate level.

| Recipe | Tail | Python Math Δ vs tail 25 (pp) | Paired item 95% CI | Paired seed 95% CI | Seeds down ≥5 pp |
|---|---:|---:|---|---|---:|
| Short | 50 | −2.42 | [−5.00, +0.17] | [−5.62, +0.79] | 1/6 |
| Short | 75 | −1.00 | [−3.50, +1.50] | [−4.37, +2.37] | 1/6 |
| Short | 100 | −2.00 | [−4.50, +0.50] | [−7.09, +3.09] | 1/6 |
| Magicoder low | 50 | −2.33 | [−5.25, +0.58] | [−11.88, +7.21] | 3/6 |
| Magicoder low | 75 | −3.67 | [−6.42, −0.92] | [−10.44, +3.11] | 3/6 |
| Magicoder low | 100 | +1.17 | [−1.83, +4.17] | [−4.64, +6.98] | 1/6 |
| Stacked | 50 | −4.42 | [−7.25, −1.67] | [−12.36, +3.53] | 4/6 |
| Stacked | 75 | −3.42 | [−6.25, −0.67] | [−7.84, +1.00] | 3/6 |
| Stacked | 100 | −1.92 | [−4.92, +1.17] | [−8.90, +5.07] | 2/6 |

## Reproduction and collection

Stage the shell scripts and `report.py` in the new scratch root's `runner/`. Run `bash runner/prepare.sh` and `bash runner/submit.sh`. The collector writes `results.md` and `jobs.psv` in the W50 scratch root.

```powershell
ssh kuma 'bash /scratch/bche/cs433-s123-push-d88fbf3-w50/runner/collect.sh'
```

## W50b same-parent soup extension

W50b adds one independent 25-update branch with data-order seed `3000+s` and W41's fixed Torch CPU and CUDA seed 42 to each of the six W50 s123 parents. Its four-way soup includes the original tail-25 checkpoint and the three new independent tail checkpoints at equal weight. The earlier W50 tails2 and tails3 are reused directly. The prospective four-way soups follow their corresponding W50 late soup tasks.

The W2 panel applies the same nested averaging to the six W42 `stack512` parents, starting with each existing tail-25 checkpoint and adding the three order seeds `1000+s`, `2000+s`, and `3000+s`. W41 trained its extra tails from W34 stacked parents. W50b checks inherited stage identity before using earlier branches. W2 uses W42's 2,220-update parent LR horizon, and s123 uses W50's 1,416-update horizon. The comparison estimates a soup effect on each base-and-parent recipe, with base and parent horizon changing together.

Both panels charge 2,830,116,177,932,451,840 FLOPs for the base, 158,622,724,348,968,960 for the shared parent, and 2,800,542,449,664,000 per 25-update ingredient. The exact four-tail total is **2,999,941,072,080,076,800 FLOPs**. The collector pairs the original tail-25 checkpoint with the nested soups by seed and validation item. The Python Math check reports each seed's paired change, the number of seeds down at least five percentage points, and seed and item 95% intervals. It also checks W50 tail endpoints 50, 75, and 100 against tail 25 on the same run.

The W50b runner lives under [w50b](w50b/). Its scratch root is `/scratch/bche/cs433-s123-push-3cd6f2e-w50b`. It publishes model and metadata hard links with SHA-256 receipts at `/scratch/bche/results/checkpoints/sft/s123-push-w50b/`.

| Kuma array | Work | Seed order |
|---|---|---|
| `5265165_[3–5%6]` | s123 four-tail soups on the existing W50 soup parents | 1, 2, 42 |
| `5265167_[0–5%6]` | W2 two-, three-, and four-tail soups | 3, 4, 5, 1, 2, 42 |
| `5265169_[0–2%6]` | s123 four-tail soups with `aftercorr:5263944` | 3, 4, 5 |

Preflight verified both base digests, all 12 parent and original tail-25 lineages, strict runtime compatibility, and the s123 early W50 soup ingredients. All 18 candidate W41 extra tails had different parent ancestry from the corresponding W42 `stack512` parent, so the W2 array trains three new ordered branches per parent. At 15:44 CET on December 10, Slurm had accepted all arrays. W50b early s123 and W2 were pending on priority and W50b late s123 was dependency-gated.

By 19:50 CET, W50 late soups and W50b early s123 had both completed with exit code `0:0` across their three slots. The W50 late two-tail scores were 44.85%, 43.58%, and 48.56%, and the corresponding three-tail scores were 44.29%, 44.76%, and 48.22% in seed order 3, 4, 5. The s123 four-tail mean on seeds 1, 2, and 42 was **48.34%**. All six W2 tasks had started, and the remaining s123 four-tail tasks were eligible and waiting on queue priority.

All six W2 tasks finished with exit code `0:0` by 19:59 CET. The W2 `stack512` curve averaged **42.80%, 43.38%, 43.27%, and 42.70%** for one, two, three, and four tails, respectively. At that check, the three late s123 four-tail tasks remained queued and the W50b archive held 21 scored model-and-metadata receipts.

The three late s123 tasks finished in 2:22–2:43 per allocation. At the 20:41 CET accounting check, all 27 W50 and W50b tasks on the six listed arrays had completed with exit code `0:0`. All 24 W50b archive entries shared model and metadata inodes with their run outputs and carried matching two-file SHA-256 manifests. Both files in all 12 four-tail entries passed direct SHA-256 readback.

| W2 tails | Mean | Seed 95% CI | Δ vs single (pp) | Paired item 95% CI | Paired seed 95% CI | Python Math | Python Math item 95% CI for Δ (pp) | Python Math seeds down ≥5 pp |
|---:|---:|---|---:|---|---|---:|---|---:|
| 1 | 42.80% | [40.03%, 45.57%] | — | — | — | 66.42% | — | — |
| 2 | 43.38% | [39.65%, 47.11%] | +0.58 | [−0.43, +1.59] | [−1.97, +3.13] | 66.92% | [−1.42, +2.42] | 0/6 |
| 3 | 43.27% | [40.10%, 46.44%] | +0.47 | [−0.58, +1.53] | [−2.40, +3.34] | 66.75% | [−1.83, +2.50] | 1/6 |
| 4 | 42.70% | [38.74%, 46.66%] | −0.10 | [−1.23, +1.03] | [−3.16, +2.96] | 67.17% | [−1.58, +3.08] | 1/6 |

W2's four-tail mean was 0.57 pp below its three-tail mean (paired item CI [−1.34, +0.18], paired seed CI [−1.66, +0.52]). Python Math averaged 0.75 pp above the original tail with four ingredients. Seed 1 accounted for the sole decline of at least five points in both W2 tails3 and tails4, with changes of −5.50 and −6.00 pp.

| s123 tails | Mean | Seed 95% CI | Δ vs single (pp) | Paired item 95% CI | Paired seed 95% CI | Python Math | Python Math item 95% CI for Δ (pp) | Python Math seeds down ≥5 pp |
|---:|---:|---|---:|---|---|---:|---|---:|
| 1 | 45.03% | [41.24%, 48.81%] | — | — | — | 64.50% | — | — |
| 2 | 46.65% | [44.24%, 49.07%] | +1.63 | [+0.48, +2.75] | [−1.11, +4.36] | 65.75% | [−1.17, +3.67] | 0/6 |
| 3 | 46.88% | [44.53%, 49.24%] | +1.86 | [+0.67, +3.06] | [−0.87, +4.59] | 67.67% | [+0.75, +5.67] | 0/6 |
| 4 | 47.22% | [45.56%, 48.87%] | +2.19 | [+0.98, +3.39] | [−1.51, +5.90] | 67.25% | [+0.42, +5.17] | 0/6 |

The fourth s123 tail added +0.33 pp over three tails (paired item 95% CI [−0.46, +1.13], paired seed 95% CI [−1.40, +2.07]). The four-tail scores in seed order 1, 2, 42, 3, 4, 5 were 48.07%, 49.19%, 47.75%, 44.97%, 45.70%, and 47.63%. Python Math improved by +2.75 pp on average versus each parent's single tail (paired seed 95% CI [−0.77, +6.27]). The six paired Python Math changes were −1.00, +9.00, +3.00, +1.50, +2.50, and +1.50 pp.

The four-tail gain on s123 exceeded the W2 four-tail gain by +2.29 pp (paired item 95% CI [+0.63, +4.00], paired seed 95% CI [−2.39, +6.98]). The item interval conditions on these six seed pairs and the fitted checkpoints. The seed interval includes zero. Base identity and parent LR horizon differ together, so the observed recipe difference leaves the independent base effect unresolved.

```powershell
ssh kuma 'bash /scratch/bche/cs433-s123-push-3cd6f2e-w50b/runner/collect.sh'
```
