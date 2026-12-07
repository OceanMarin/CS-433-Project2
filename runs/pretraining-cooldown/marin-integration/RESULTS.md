# Marin 192-token SFT integration on Kuma

The cooldown base scored -0.1147 percentage points relative to the pre2394 replay on the 638-item public validation suite.

| Base | Slurm | Updates | SFT positions | SFT FLOPs | Cumulative FLOPs | Official score |
|---|---|---:|---:|---:|---:|---:|
| cd25 | `5226975_0` | 871 | 85,622,784 | 6.625934757435802e+16 | 1.0631163976482816e+18 | 25.637101% |
| pre2394 | `5226975_1` | 871 | 85,622,784 | 6.625934757435802e+16 | 1.0375559604668989e+18 | 25.751766% |

## Protocol and compute

Both arms ran `sft_run.slurm` and `analyze.py` from team commit `9796ab994331a7eabc27792091aedb5c76e2dd2d`. The adapter changes scratch paths and base identifiers. Both arms use one L40S, seed 42, fresh optimizer state and `gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5`. The geometry is 32 by 192 positions per microbatch and 16 microbatches per update, for 98,304 positions per update. The FLOP ledger uses the model's context-1,024 estimate of 773,851,824 FLOPs per position and counts all dense training positions, including padding.

The loader can stop when it consumes the dataset. `NITERS=1120` is the configured cap. The table uses the final checkpoint step and ledger as the measured update and compute receipts.

The cooldown arm's cap gives 1.0820585073451991e+18 cumulative FLOPs against the course budget of 3e18. Marin's 8.1% is the earlier 210-update share of the 2,604-update full-context allocation. At 192 tokens the old envelope accommodates 1,120 updates for pre2394 and 784 for the cooldown base. The same requested cap was used for both arms. The frozen bases differ in mixture, cooldown and pretraining updates, so this comparison measures the resulting base choice under one SFT recipe.

Marin's checked-in `sl192` evaluation reports 26.022109%. Its SFT ledger corresponds to 871 updates at this geometry. It lacked a checkpoint manifest binding the exact tokenizer, training arguments and SFT inputs to that output. The matched pre2394 replay provides the comparison reference.

## Data and tokenizer

Data preparation job `5226894` followed the relevant entries of Marin's `sft_study.json`. The CPU preprocessing used the MIG partition's available scheduling slot. The build prefixes below are from his preparation receipt `5191271`. GSM8K and MBPP were reused from the matching bche cache, and TinyGSM and MetaMathQA were built under the experiment's own scratch path.

The first archive applied Windows CRLF line endings. Data preparation completed, but its byte-level suite check stopped and the initial training array was cancelled before dispatch. The replacement archive preserves the exact Git LF blobs. The old and new suite checksums differ solely by line endings, and the two existing cache outputs matched Marin's recorded fingerprints.

| Source | Training rows | Marin build prefix | Replay fingerprint | Prefix match |
|---|---:|---|---|---|
| gsm8k | 7,100 | `041b5f20507a` | `041b5f20507a8f447a021ada64493c105b7c96fd91b3abf44a9832dcd827b3ab` | True |
| mbpp | 446 | `b141a30b4cec` | `b141a30b4cec0defb7fec941a2a3d7422d151e35770f4956205a0cedae0f0bb5` | True |
| metamathqa | 233,209 | `1fdb072cdec5` | `1fdb072cdec5bb5d8d6828afb5f072eff7a1534bb000bea9e7466200befcc579` | True |
| tinygsm | 300,000 | `d9fe02320b57` | `d9fe02320b57694573f7332666c095707f0cfd6512d6636bc3e64663d12ceb98` | True |

Both replays used byte-identical tokenizer files verified against both base archives. The tokenizer used by the historical `sl192` evaluation remains unverified. `fingerprints.json` contains complete replay input identities.

The shared base, its base-only metadata, tokenizer and compact cooldown report are under `/scratch/bche/results/checkpoints/bche_fm40_cp40_cd25_pre2457`. The `mollagno` and `bozkurt` ACLs grant read access to files and traversal to directories. SHA-256 verification passed for the shared files.

## `analyze.py` outputs

### cd25

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   12.5    0.0    0.0   98.5   129     0.0      1.5
gsm8k_easy     147   29.3    0.0    0.0  100.0   165     0.0      0.0
python_math    200   57.5    0.0    0.0    0.0   184     0.0      0.0
mbpp_easy       91    3.3    0.0    0.0    1.1   182     0.0      0.0
```

### pre2394

```text
subset           n   acc%  calc% fence%  ####%   tok  trunc%  noextr%
---------------------------------------------------------------------
arithmetic     200   16.0    0.0    0.0  100.0   151     0.0      0.0
gsm8k_easy     147   20.4    0.0    0.0  100.0   169     0.0      0.0
python_math    200   65.5    0.0    0.0    0.0   188     0.0      0.0
mbpp_easy       91    1.1    0.0    0.0    0.0   245     0.0      0.0
```
