# W2 four-rank pretraining replay

**Complete. The replayed W2 checkpoint differs from the archive.** Job `5272745` completed from random seed-42 initialization on four L40S GPUs with the frozen W2 corpus and tokenizer. The step-4,737 checkpoint has the same recorded data fingerprints, loader cursor, token count and training FLOPs, but a different SHA-256. [W59 fixed-base results](../RESULTS.md)

The archived W2 d14 job `5229533_1` ran on four L40S GPUs. The base log starts at 22:14:12 and records the final checkpoint at 00:10:24, about **1 h 56 min of wall time or 7.75 L40S GPU-hours**. Its 2 h 16 min 43 s Slurm allocation also covered subsequent SFT and evaluation. The replay requests four GPUs on one node for **4 h wall time** to leave queue-independent runtime margin.

The replay uses a fresh scratch root, the same frozen W2 catalog corpus and tokenizer read-only, and the W59 locked GPU environment. It runs the ordinary pretraining backend used by the candidate runner. It uses d14, full attention at 1,024 positions, batch 512, microbatch 32 per rank, 4,737 updates, matrix LR 0.02, the archived 20/40/40 mixture, and 0.25 warmdown. No SFT is launched. This isolates pretraining from a fresh catalog or tokenizer rebuild.

Kuma **job `5272745`** completed with exit code `0:0` in 1 h 57 min 22 s on `kl018`.

| Step-4,737 result | SHA-256 | Validation BPB |
|---|---|---:|
| Archived W2 | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` | 0.84094929 |
| Pretraining replay | `356db031070201814bd33ed0441b5e7f8dc93dca468f9d2d598f3a2391cbd697` | 0.84108085 |

The collector verified **2,830,116,177,932,451,840 FLOPs**, equal model configurations and corpus fingerprints, and an identical terminal loader cursor. The first logged loss difference occurred at update 5 (archive 10.168440, replay 10.168439). The terminal weights have a maximum absolute difference of 50 and a relative L2 difference of 0.869423445. The BPB comparison describes the recorded pretraining validation metric. This replay did not train or evaluate a downstream policy from the new base.

```bash
ssh kuma 'bash /scratch/bche/cs433-repro-w2-pretrain-797556a/runner/collect.sh'
```
