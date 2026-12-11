# W2 four-rank pretraining replay

**Pending.** W59 reproduced the selected split2-t50 SFT artifacts across two L40S nodes when starting from the same frozen W2 weight file. This replay starts from random seed-42 initialization and tests whether W2 itself reproduces byte for byte. The archived step-4,737 SHA-256 is `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`. [W59 fixed-base results](../RESULTS.md)

The archived W2 d14 job `5229533_1` ran on four L40S GPUs. The base log starts at 22:14:12 and records the final checkpoint at 00:10:24, about **1 h 56 min of wall time or 7.75 L40S GPU-hours**. Its 2 h 16 min 43 s Slurm allocation also covered subsequent SFT and evaluation. The replay requests four GPUs on one node for **4 h wall time** to leave queue-independent runtime margin.

The replay uses a fresh scratch root, the same frozen W2 catalog corpus and tokenizer read-only, and the W59 locked GPU environment. It runs the ordinary pretraining backend used by the candidate runner. It uses d14, full attention at 1,024 positions, batch 512, microbatch 32 per rank, 4,737 updates, matrix LR 0.02, the archived 20/40/40 mixture, and 0.25 warmdown. No SFT is launched. This isolates pretraining from a fresh catalog or tokenizer rebuild.

Kuma accepted **job `5272745`**. At the 02:21 CET check on December 11 it was pending on GPU QoS, with a provisional start around **05:29 CET**. The detached windowless watcher will collect the final receipt and notify the coordinator.

The collector verifies the inherited corpus fingerprints, step, token count, and exact **2,830,116,177,932,451,840 FLOP** ledger, then compares the final checkpoint SHA-256, validation BPB, loader cursor, and early logged loss. If the weights differ, it reports maximum absolute and relative L2 weight differences.

```bash
ssh kuma 'bash /scratch/bche/cs433-repro-w2-pretrain-797556a/runner/collect.sh'
```
