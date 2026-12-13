# W53 code-only RL reproduction

**Replays complete. The archived policy did not reproduce byte for byte.** Replay A matched every archived SFT checkpoint and the starting soup, then scored **50.8016%** after RL. Replay B first diverged at its first SFT parent and scored **50.4324%** after RL. Both terminal ledgers remained below the strict cap. The promoted reference scored **53.1011%** with **40,014,516** measured code tokens in 841 RL updates and a measured recorded ledger of **2,998,445,168,526,137,856 FLOPs**. [Package receipts](../submission-rl-code/README.md)

## Standalone recipe

`runs/experiment-rl-code.sh` rebuilds the catalog sources, the fixed tokenizer, and W2 at update 4,737, then trains two 457-update stack512 parents on horizon 716 and two 25-update tails on horizon 150. Each lineage uses its original seed, 53201 or 53202, for both stages. The runner regenerates the complete-conversation parent selection and uses the repository's W38 boundary adapter and historical SFT wrappers with the starter `chat_sft.py` source. The compatibility copy matches the source in repository commit `9796ab9`. It avoids switching this candidate to the later built-in SFT seed and stop handling, which W59 found can yield different weights despite matching packed data.

The FP64 mean of the two tails starts stock `scripts.chat_rl` on one GPU with the original **40,000,000 code-token target**, zero math tokens, and save interval 200. Stock RL selects its problem order with the local stream seed 1234. The engine seeds per-problem sampling generators from the item ID and RL step. Global Torch seeds are 42 through `compute_init`. These facts establish seeded sampling for identical inputs. The stock RL invocation does not enable the strict SFT deterministic adapter, so byte reproducibility remains an empirical check.

The base plus SFT ledger is **2,938,105,094,791,495,680 FLOPs**. The launch preserves the fixed RL pipeline and its whole-step token stopping rule. Before packaging, the verifier checks the measured sum and cumulative ledger against the exact 3e18 cap at every saved step, including the terminal step. The measured contributions accumulate across updates, so an in-cap terminal ledger bounds the unsaved steps. The check rejects packaging if a replay exceeds the cap. The packaged run used 60,340,073,734,642,040 measured RL FLOPs, about 1.55e15 FLOPs below the cap overall.

## Replay and collection

The from-scratch runner has no W53 scratch dependency. The separate replay harness uses archived W53 receipts as read-only references, then runs the same policy-building function from the frozen W2 checkpoint, official tokenizer, and prepared catalog data. It creates distinct output directories and compiler caches. The jobs use disjoint L40S node pools and each runs `scripts.evaluate --submission`. The collector checks the base, two parents, two tails, soup, final policy, official predictions, and the recorded measured ledger. The archive comparison reports the first differing SHA-256 and the first divergence in rounded RL reward/token logs.

Scratch root `/scratch/bche/cs433-repro-rl-code-b4df3a0`.

| Replay | Slurm job | State |
|---|---:|---|
| A, initial | `5279499` | Failed before the first SFT update on kl018 |
| B, initial | `5279501` | Failed before the first SFT update on kl015 |
| A, corrected launcher | `5283436` | Completed in 03:33:37 on kl010 |
| B, corrected launcher | `5283438` | Completed in 03:47:14 on kl003 |

The initial jobs both reached parent setup, where the compatibility working directory caused the trainer to look for `solvers/default.py` inside that directory. The corrected launcher loads the same frozen SFT source while retaining the checkout as the working directory. The frozen recipe, data and training arguments carry over. The initial working directories and receipts are preserved under `failed-initial/`, and Slurm logs remain under `logs/`.

The detached, windowless watcher checks the actual job states and replay receipts. Preflight verified the W53 input checksum manifest, the historical policy and soup digests, and the measured cap across the archived RL snapshots. The frozen RL and evaluator implementation files matched byte for byte. The two validation JSONL files matched after line-ending normalization. CPU preflight compiled the historical SFT adaptation, tested the corrected launcher, and regenerated the W42 parent row selection byte for byte.

```bash
ssh kuma 'bash /scratch/bche/cs433-repro-rl-code-b4df3a0/replay.sh collect'
```

From the repository root, the standalone launch is `NPROC=4 bash runs/experiment-rl-code.sh` with a fresh output directory. The frozen-base replay does not measure the byte repeatability of a new W2 pretraining run.

## Stage hashes

| Stage | Archived SHA-256 | Replay A SHA-256 | Replay B SHA-256 |
|---|---|---|---|
| W2 base | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` | Same as archive | Same as archive |
| Parent 53201 | `640d12c162bfc090a875297c4428bc4277261e623e4d449ca5de65a9bf9f9c86` | Same as archive | `91c736fb4e186e1452c0265f134b4646cbf3df1cf4da07ab1925b3e2c030a5f5` |
| Tail 53201 | `31c5c239caee14dd795e6caff9e832d4d0379334ea1e5f70d62b4303d62d0765` | Same as archive | `db87e12895b3729f605178a3faba33daae041cfa218bcdb3b6f97a122125e408` |
| Parent 53202 | `ce7a8aeeb99bb7d80805dcab3437f9d439be4bf0cf5098117c370521df7b264b` | Same as archive | `f45747796eb1b7856a590ad35a4f94211405eebb038091a79ced6402651390ac` |
| Tail 53202 | `cc863088a0eb987e1eb1ad986ae04a217b71eb34e7f71d15293bbceb269bc83d` | Same as archive | `a8117682d83a325e74edac05d14a1623a1eb636b2189ee7d4b376b9ad12e4789` |
| Starting soup | `9498626d80d3f6bf36114f3e053f1ac4c935d734f9de4ca9fb7504d5937e499c` | Same as archive | `4d6d6cdec42e2c611eb9ec2a486587b47ff1a85be4bf6bb660ad61b8833c5a1c` |
| Packaged policy | `c3cdb4c96aeccbca428a4d4138083437442f7e071144f2f78b1a837a8b5b56bb` | `22b59add8b64a068978dedac601eafe01644b9f85979c25953171e6fc0747a91` | `e2b69540dc4a722cde6d5552a285b07428c030e67eeafe2ca12151639e5c2d79` |

## Packaged evaluation and measured budget

| Policy | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Overall | RL steps | Measured code tokens | Recorded total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Archive | 84.00% | 44.22% | 71.00% | 13.19% | 53.1011% | 841 | 40,014,516 | 2,998,445,168,526,137,856 |
| A | 84.50% | 40.82% | 68.00% | 9.89% | 50.8016% | 843 | 40,044,760 | 2,998,573,572,917,875,712 |
| B | 82.00% | 43.54% | 68.50% | 7.69% | 50.4324% | 839 | 40,015,495 | 2,998,459,056,335,980,032 |

The saved measured totals at updates 200, 400, 600, 800, and terminal were within budget for both replays. Terminal RL FLOPs were 60,468,478,126,380,016 for A and 60,353,961,544,484,416 for B. Each packaged evaluator scored all 638 items and reported within budget. A's saved prediction SHA-256 was `40a0cd376971085547e73a3d78c6f012af421c18d8d60a7a3fae308378120d1b` and B's was `bf40db7bc0630661bc46b74eedf5a9f93ee9b383dd19bb29f2bb0b06939ec7d9`.

## Where the replays diverge

- **A isolates the RL-stage difference.** It enters stock RL from byte-identical soup weights. The printed reward and token counts agree at RL step 1. At step 2, A logs reward 0.418 and 96,000 rounded cumulative code tokens, while the archive logs 0.414 and 95,400. There are no first-step tensor or rollout receipts, so the exact operation that first diverges is unobserved.
- **B diverges in its first SFT parent.** All three logs record loss 0.524966 at the first update. B records 0.602160 at the second update while A and the archive record 0.602164. B starts RL from different soup weights, and its rounded reward/token log differs at step 1. Its RL run cannot isolate a same-soup RL effect.
- **RL sampling has explicit seeds.** The fixed code stream uses seed 1234, and sampling seeds are derived from item ID and update. The A result shows that those seeds and identical start weights still permit observed end-to-end RL divergence. The available logs do not identify whether a kernel, runtime timing, or another numerical path caused it. Both replays ran on L40S with driver 560.35.03, on different nodes.

## Cold-start base

**Complete.** The canonical policy stage scored **48.9615%** on the 638-item official validation suite from the rebuilt W2 checkpoint, 4.14 pp below the archived W53 r02 package. Kuma job `5310078` completed in 2 h 48 min 59 s on one L40S on `kl007`. The run used the step-4,737 W2 checkpoint rebuilt by job `5272745` and reused the prepared corpus and tokenizer. [W2 pretraining replay](../repro-split2-t50/pretrain/RESULTS.md)

The run used both original SFT seed lineages, the 457-update parents and 25-update tails, the FP64 soup, and the stock 40M code-token RL target. The final package was the sole evaluation. Scratch root `/scratch/bche/cs433-repro-rl-code-cold-356db031`, with the audit at `run/audit.json` and the official evaluation at `run/nanochat/evaluation.json`.

| Subset | Correct / items | Accuracy |
|---|---:|---:|
| Arithmetic | 159 / 200 | 79.50% |
| GSM8K Easy | 58 / 147 | 39.46% |
| Python Math | 134 / 200 | 67.00% |
| MBPP Easy | 9 / 91 | 9.89% |
| **Official equal-subset mean** | **638 items** | **48.9615%** |

The terminal checkpoint used 40,027,040 code tokens and zero math tokens over 837 updates. Measured RL FLOPs were 60,503,224,154,428,072, including 11,081,271,185,722,792 rollout FLOPs. The base contributed 2,830,116,177,932,451,840 FLOPs and SFT contributed 107,988,916,859,043,840 FLOPs. Both the stored cumulative ledger and the sum of the measured stage entries passed the strict cap at every saved checkpoint. The terminal sum of stage entries was **2,998,608,318,945,923,752 FLOPs**, with **1,391,681,054,076,248 FLOPs** of headroom. The official evaluator read the rounded stored cumulative ledger and reported within budget.

| Saved RL step | Cumulative code tokens | Recorded total FLOPs | Sum of stage entries |
|---:|---:|---:|---:|
| 200 | 9,690,045 | 2,952,971,382,226,571,264 | 2,952,971,382,226,571,288 |
| 400 | 19,263,430 | 2,967,456,360,726,494,208 | 2,967,456,360,726,494,272 |
| 600 | 28,765,677 | 2,981,732,548,782,785,536 | 2,981,732,548,782,785,536 |
| 800 | 38,272,278 | 2,995,977,529,480,993,280 | 2,995,977,529,480,993,040 |
| 837 | 40,027,040 | 2,998,608,318,945,923,584 | 2,998,608,318,945,923,752 |

| Stage | SHA-256 |
|---|---|
| Rebuilt W2 base | `356db031070201814bd33ed0441b5e7f8dc93dca468f9d2d598f3a2391cbd697` |
| Parent 53201 | `8fb8bcf7194274863eb16aa685e0cb7f2b5e04b1a2c2c7eaa9167c51e61cdd91` |
| Tail 53201 | `b08492f645439cb84dd87ad47bf684bdaea95cdf797981408786b3b37bff8a0d` |
| Parent 53202 | `e34ce5ecb4e8fd058c4f6b0066b90bf24249232b4d3bc31dedf789fbf2c8284d` |
| Tail 53202 | `18fd3f859e5781806554d1bd952a53d1a3412996a40d1f81b39841bb4103545f` |
| Starting soup | `6861ba35c92475f4b4d37e50476c283155e0560dd89a5edb68521e14dab58d2f` |
| Final packaged policy | `c2e58214be7719883b192254dc42b76e7a1668a43473115f8a41e4048c38d6e9` |
| Official predictions | `4c78fc3e7a01e120c75195c914facd1445c1acb20bfef78039486185549389f7` |

This is one end-to-end policy outcome on a rebuilt base. It changes the starting weights and includes the SFT and RL variation observed in the archived-base replays. The seven-replicate historical code-RL mean is 51.43% (SD 1.69 pp). [W53 panel](../rl-soup/RESULTS.md)
