# Exploration compute accounting

**958.77 allocated GPU-hours** for user bche in account cs-433 through 2026-12-11T03:19:01+01:00. The committed records support an estimated **2.5000e+20 training FLOPs** across cataloged work, including the submission, or **2.4700e+20 FLOPs** after removing the submitted lineage once. The FLOP estimate has incomplete coverage and is separate from scheduler allocation time.

## Allocated GPU-hours

Slurm queried all visible clusters and returned 1,122 allocation records. The earliest visible start was 2026-12-02T17:44:56. 4 GPU allocations were running at the snapshot. We count elapsed seconds times allocated GPU count, deduplicate allocation records by cluster and SLUID, and count individual array tasks. Generic and typed GPU TRES are alternative descriptions of the same GPUs. Hours include launch overhead, idle time, evaluation, failed and cancelled jobs, and elapsed time on running jobs.

Allocation snapshot SHA-256 (UTF-8 with LF): a2f8b1a58ef1469c6042f078e4cd2255d6ea23d67a4839fc0c2aff54b7576179.

| State | GPU-hours |
|---|---:|
| CANCELLED | 0.30 |
| COMPLETED | 909.18 |
| FAILED | 22.58 |
| RUNNING | 26.71 |
| **All states** | **958.77** |

| Slurm study prefix or job name | GPU allocations with elapsed time | GPU-hours | Noncompleted GPU-hours |
|---|---:|---:|---:|
| W38 | 68 | 76.04 | 0.00 |
| W47 | 26 | 41.99 | 5.49 |
| W19 | 16 | 39.00 | 0.00 |
| W55 | 9 | 37.99 | 26.71 |
| W21 | 16 | 37.38 | 0.00 |
| W39 | 19 | 34.40 | 0.00 |
| W29 | 7 | 28.98 | 0.00 |
| W24 | 10 | 28.25 | 0.00 |
| W31 | 12 | 28.06 | 0.00 |
| W12 | 12 | 27.70 | 0.00 |
| W34 | 37 | 27.41 | 4.32 |
| cs433-full | 3 | 25.49 | 0.00 |
| W14 | 12 | 24.90 | 0.00 |
| W37 | 26 | 24.38 | 0.00 |
| W35 | 19 | 23.54 | 0.01 |
| W17 | 14 | 21.89 | 0.00 |
| W18 | 12 | 20.66 | 0.00 |
| W41B | 123 | 19.45 | 0.00 |
| d14-check | 8 | 18.96 | 0.00 |
| W10B | 8 | 18.87 | 0.00 |
| W10 | 8 | 18.62 | 0.00 |
| fullbudget | 5 | 18.56 | 0.13 |
| pretrain-size | 2 | 16.22 | 0.00 |
| mixture-full | 2 | 15.97 | 0.00 |
| cs433-alloc | 4 | 14.03 | 0.00 |
| cs433-refine | 4 | 13.25 | 0.00 |
| W3C | 1 | 12.87 | 0.00 |
| W25B | 12 | 12.69 | 0.00 |
| W23 | 7 | 10.03 | 0.00 |
| W11 | 7 | 9.45 | 0.00 |
| W46 | 22 | 9.11 | 0.00 |
| W51 | 36 | 9.01 | 0.00 |
| W51D | 12 | 8.65 | 0.00 |
| W2C | 5 | 8.63 | 0.00 |
| W32 | 15 | 8.61 | 0.00 |
| W52B | 12 | 8.44 | 0.00 |
| W50 | 15 | 7.14 | 0.00 |
| cs433-bche-baseline | 2 | 6.78 | 3.15 |
| W44 | 18 | 6.64 | 0.00 |
| cs433-pretrain-2x2 | 2 | 6.49 | 0.00 |
| cs433-pretrain-mix | 3 | 6.49 | 0.00 |
| cs433-cooldown | 4 | 6.47 | 6.19 |
| W52 | 11 | 6.47 | 0.00 |
| cs433-curriculum | 2 | 6.45 | 0.00 |
| cs433-matrix-lr | 2 | 6.32 | 0.00 |
| W28 | 12 | 6.31 | 0.00 |
| cs433-seedcheck | 2 | 6.25 | 0.00 |
| W59 | 9 | 5.93 | 0.00 |
| sft-schedule | 15 | 5.80 | 0.00 |
| W28B | 9 | 4.76 | 0.00 |
| W42 | 12 | 4.22 | 0.00 |
| W58 | 7 | 4.16 | 0.00 |
| W48 | 6 | 3.62 | 0.00 |
| sft-final-singles | 9 | 3.57 | 0.00 |
| W36C | 6 | 3.35 | 0.00 |
| W27 | 5 | 3.34 | 0.00 |
| W54 | 42 | 3.22 | 2.79 |
| sft-seed | 10 | 3.17 | 0.00 |
| base-selection | 6 | 3.15 | 0.00 |
| W3E | 5 | 2.79 | 0.00 |
| mixture-combo | 6 | 2.72 | 0.00 |
| W51B | 9 | 2.23 | 0.00 |
| sft-code | 18 | 2.12 | 0.09 |
| sft-calculator | 12 | 1.94 | 0.00 |
| W25 | 6 | 1.83 | 0.00 |
| W3D | 6 | 1.77 | 0.01 |
| W6B | 7 | 1.66 | 0.00 |
| W57 | 16 | 1.60 | 0.00 |
| W29B | 3 | 1.57 | 0.00 |
| sft-ablation | 10 | 1.53 | 0.00 |
| size-combo-d16 | 3 | 1.53 | 0.00 |
| marin | 7 | 1.52 | 0.07 |
| W41 | 13 | 1.27 | 0.00 |
| W2B | 5 | 1.19 | 0.00 |
| W20 | 12 | 1.07 | 0.00 |
| W36 | 15 | 1.07 | 0.07 |
| W50B | 12 | 1.01 | 0.00 |
| W53 | 6 | 0.96 | 0.00 |
| size-combo-d10 | 3 | 0.93 | 0.00 |
| sft-calc-screen | 9 | 0.89 | 0.00 |
| W26 | 9 | 0.77 | 0.00 |
| W3B | 3 | 0.75 | 0.50 |
| W56 | 10 | 0.72 | 0.00 |
| soup-interp | 8 | 0.59 | 0.00 |
| sl192-seeds | 3 | 0.55 | 0.00 |
| sft-calc-sweep | 3 | 0.46 | 0.00 |
| W40 | 26 | 0.44 | 0.00 |
| W30 | 4 | 0.43 | 0.00 |
| sft-combo | 6 | 0.43 | 0.00 |
| W22 | 5 | 0.39 | 0.00 |
| soup-collapse-audit | 3 | 0.13 | 0.00 |
| cs433-mix-prepare | 1 | 0.12 | 0.00 |
| W60 | 1 | 0.08 | 0.00 |
| python | 9 | 0.04 | 0.02 |
| W49 | 2 | 0.04 | 0.02 |
| rl-scout | 2 | 0.02 | 0.00 |
| sft-raw | 3 | 0.01 | 0.00 |
| W49B | 1 | 0.01 | 0.00 |
| sft-code-data | 2 | 0.01 | 0.00 |
| sbatch | 1 | 0.00 | 0.00 |
| **Total** | **1105** | **958.77** | **49.59** |

## Ledger-attributed training FLOPs

Committed revision: 4453b3346006e2b98f1f37db603d8d7e2266c1be. Scanned 1,350 JSON paths with stage lists in runs/ and results/pretraining/ and found 1,459 distinct stage UIDs before collapsing snapshot prefixes. Repeated inherited UIDs, including the shared bases, count once. We keep the longest observed entry for matching SFT or RL output trajectories with the same ancestry and configuration. We kept 0 same-step conflict groups separate because they cannot be uniquely identified as aliases. The base catalog anchors producer labels. Other entries use the direct checkpoint study when available, and inherited stages without a single source label appear as unresolved. This table covers committed team records, which include imported reference artifacts, and has no one-to-one join to Slurm titles.

| Ledger study | Stages | Pretraining FLOPs | SFT FLOPs | RL FLOPs |
|---|---:|---:|---:|---:|
| Shared producer unresolved | 98 | 0.0000e+00 | 5.6185e+18 | 7.1593e+16 |
| W41b original split2 | 4 | 0.0000e+00 | 1.6982e+17 | 0.0000e+00 |
| W59 selected package | 4 | 0.0000e+00 | 1.6982e+17 | 0.0000e+00 |
| anneal-d14 | 34 | 1.1320e+19 | 9.8534e+17 | 9.0562e+16 |
| baseline | 2 | 1.0224e+18 | 3.4081e+16 | 0.0000e+00 |
| coarse | 8 | 3.9704e+18 | 2.5560e+17 | 0.0000e+00 |
| code-select | 22 | 5.6602e+18 | 1.6982e+18 | 0.0000e+00 |
| cooldown | 5 | 1.9937e+18 | 1.8554e+17 | 0.0000e+00 |
| curriculum | 4 | 1.9937e+18 | 1.1928e+17 | 0.0000e+00 |
| d14-check | 56 | 5.6602e+18 | 4.5853e+18 | 0.0000e+00 |
| factorial | 5 | 1.9937e+18 | 1.8554e+17 | 0.0000e+00 |
| full-budget | 68 | 8.4191e+18 | 4.1624e+18 | 0.0000e+00 |
| fullbudget-mixture | 143 | 5.6608e+18 | 9.3947e+18 | 0.0000e+00 |
| fullbudget-warmdown | 1 | 2.8307e+18 | 0.0000e+00 | 0.0000e+00 |
| matrix-lr | 5 | 1.9937e+18 | 1.8554e+17 | 0.0000e+00 |
| mbpp-lift | 14 | 5.6602e+18 | 1.0189e+18 | 0.0000e+00 |
| mixture | 4 | 1.9937e+18 | 1.1928e+17 | 0.0000e+00 |
| mixture-full | 14 | 5.6614e+18 | 8.4076e+17 | 0.0000e+00 |
| pretrain-arith | 22 | 5.6602e+18 | 1.6982e+18 | 0.0000e+00 |
| pretrain-data-budget | 25 | 1.4465e+19 | 1.5284e+18 | 0.0000e+00 |
| pretrain-doc-packing | 21 | 8.4903e+18 | 1.5284e+18 | 0.0000e+00 |
| pretrain-mixture-d14 | 21 | 8.4903e+18 | 1.5284e+18 | 0.0000e+00 |
| pretrain-opt-d14 | 28 | 1.1321e+19 | 2.0218e+18 | 0.0000e+00 |
| pretrain-selection-d14 | 26 | 5.6602e+18 | 1.1030e+18 | 0.0000e+00 |
| pretrain-sft-only | 39 | 8.4903e+18 | 3.0568e+18 | 0.0000e+00 |
| pretrain-weight-avg | 13 | 2.8301e+18 | 1.0189e+18 | 0.0000e+00 |
| refinement | 10 | 3.9533e+18 | 4.0516e+17 | 0.0000e+00 |
| schedule | 10 | 2.8307e+18 | 4.3749e+17 | 0.0000e+00 |
| seedcheck | 4 | 1.9937e+18 | 1.1928e+17 | 0.0000e+00 |
| selection | 2 | 5.6614e+18 | 0.0000e+00 | 0.0000e+00 |
| selection-ablation | 21 | 8.4922e+18 | 1.2611e+18 | 0.0000e+00 |
| sft-redesign | 51 | 7.6408e+18 | 6.6245e+18 | 0.0000e+00 |
| size | 14 | 5.6597e+18 | 7.8190e+17 | 0.0000e+00 |
| **Machine-readable subtotal** | **798** | **1.6747e+20** | **5.2842e+19** | **1.6216e+17** |

### Completed panels with text ledgers

We add verified fresh training absent from the machine-readable inventory. We subtract the one archived W41b soup and the packaged W59 rerun from their respective study counts. The shared frozen bases and reused parents are already charged where evidenced.

| Study | New SFT updates | FLOPs | Charging rule |
|---|---:|---:|---|
| [W35 matched architecture](../pretrain-architecture/RESULTS.md) | — | 6.8551e+18 | Four completed pilots and two newly trained full bases. |
| [W47 literature architectures](../arch-lit/RESULTS.md) | — | 1.1319e+19 | Four completed pilots and three completed full bases. Pilot and full jobs start from scratch. |
| [W41b original split2](../weight-averaging/w41b/extension/RESULTS.md) | 3,032 | 3.3965e+17 | Two of the three soups. Archived r01 is in the UID inventory. |
| [W41b extension](../weight-averaging/w41b/extension/RESULTS.md) | 4,548 | 5.0947e+17 | Three additional tail-25 soups. |
| [W51 and W51b](../weight-averaging/w51/RESULTS.md) | 22,740 | 2.5474e+18 | Fifteen published soups. Includes all four original arms and the three s123 extensions. |
| [W51d shared trunk](../soup-collapse/trunk/RESULTS.md) | 18,192 | 2.0379e+18 | Twelve soups, one shared trunk charged per soup. Independent controls reused. |
| [W52](../weight-averaging/w52/RESULTS.md) | 13,642 | 1.5282e+18 | Two parent soups, six other screen soups, one gated tail-50 soup. |
| [W52b](../weight-averaging/w52/w52b/RESULTS.md) | 18,192 | 2.0379e+18 | Twelve fresh soups. Original W52 controls reused. |
| [W56c tail-length curve](../soup-tail-length/RESULTS.md) | 9,096 | 1.0189e+18 | Six fresh length-screen soups. |
| [W57 tail hyperparameters](../soup-tail-hparams/RESULTS.md) | 1,200 | 1.3443e+17 | Three parents per arm. Four 75-update and one 100-update tail recipes. Shared parents reused. |
| [W58 parent-recipe screen](../soup-parent-recipe/RESULTS.md) | 9,096 | 1.0189e+18 | Six fresh s123 parent-recipe soups. |
| [W59 reproducibility rerun B](../repro-split2-t50/RESULTS.md) | 1,516 | 1.6982e+17 | Charges the separate rerun once. Packaged rerun A is in the UID inventory. |
| **Text-ledger subtotal** | | **2.9517e+19** | |

- Total evidenced training compute: **2.5000e+20 FLOPs**.
- Evidenced exploration after subtracting the exact 2,999,941,072,080,076,800-FLOP submission lineage once: **2.4700e+20 FLOPs**.

Unarchived jobs, partial work without a saved ledger, and ambiguous text-only runs are outside the FLOP estimate. Slurm time includes those allocations if visible. The ledger estimate excludes evaluation and data-selection compute. No GPU-hour-to-FLOP conversion or estimate of GPU utilization was used.

## Reproduction

From the repository root, capture Slurm through Kuma and run the aggregator. Running allocations and accounting retention can change the snapshot.

```bash
ssh kuma 'date -Is; sacct -M all -a -X -D -u bche -A cs-433 -S 1970-01-01 -nP -o Cluster%30,SLUID%32,JobIDRaw%28,JobID%32,JobName%120,State%35,ElapsedRaw,AllocTRES%250,Start,End,Restarts' > /tmp/cs433-sacct.psv
python runs/compute-accounting/account.py /tmp/cs433-sacct.psv
```
