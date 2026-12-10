# W41b split2-r01 submission

The single submitted policy averages the seed-101 and seed-102 tail-25 checkpoints with equal weights. The [official packaged evaluation](evaluation.json) reproduced **48.8772%** on all 638 validation problems. The strict compute ledger is **2,999,941,072,080,076,800 FLOPs**.

| Artifact | Kuma location | SHA-256 |
|---|---|---|
| Packaged policy | `/scratch/bche/results/submission/w41b-split2-r01/policy/model_000000.pt` | `fbd2b4543d068c981b7897665e337c2f6b56561442cee7b45987a653aee63a52` |
| Original averaged checkpoint | `/scratch/bche/results/checkpoints/sft/weight-averaging/split2-r01/model_000000.pt` | `fbd2b4543d068c981b7897665e337c2f6b56561442cee7b45987a653aee63a52` |
| Shared W2 base | `/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14/model_004737.pt` | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` |

The [ingredient manifest](ingredients.json) records the parent and tail weights and their digests. The [packaging log](make_submission.log) shows that the official packager accepts the five-stage ledger and found seven matching catalog fingerprints with zero warnings. The data card records all seven uses.

| Count | Stage | Updates per stage | FLOPs per stage |
|---:|---|---:|---:|
| 1 | Shared W2 pretraining | 4,737 | 2,830,116,177,932,451,840 |
| 2 | Independent complete-conversation parents | 733 | 82,111,904,624,148,480 |
| 2 | Independent tails | 25 | 2,800,542,449,664,000 |

The historical soup already has a valid merged ledger. Its five records equal the union of the two original tail ledgers by stage UID. The new [exporter](../weight-averaging/export_split2.py) performs the same union and uses W41's FP64 accumulation followed by conversion to the original per-tensor dtype. Applying it to the two saved branches reproduced the original soup file byte for byte.

Kuma job `5264024` completed with exit code `0:0` in 48 seconds on one L40S. The [evaluator log](evaluate.log) reports:

```text
              code/mbpp_easy:   8.79%  (n=91)
            code/python_math:  71.00%  (n=200)
             math/arithmetic:  71.50%  (n=200)
             math/gsm8k_easy:  44.22%  (n=147)
                 FINAL SCORE:  48.88
                status: OK, within budget
Evaluation time: 37s
```

## From-scratch rebuild

Run [the split2 runner](../experiment-split2.sh) from the repository root with four GPUs and a fresh data directory.

```bash
NPROC=4 NANOCHAT_BASE_DIR="$(mktemp -d)" SUBMISSION_DIR=submission-split2 bash runs/experiment-split2.sh
```

The runner prepares the seven catalog sources, builds the fixed tokenizer, and trains the d14 W2 base at 1,024 positions with a batch of 512 and a 20/40/40 FineWeb/FineMath/CodeParrot mixture. Both branches use the same newly built base. Each parent uses 512 positions with whole-conversation isolation, batch 192, microbatch 12, and 733 updates on a 1,149-update schedule. It uses `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1` and an initial LR fraction of 0.8. Each tail uses 192 positions, batch 512, microbatch 32, and 25 updates on a 150-update schedule. It uses `gsm8k:16,mbpp:8,tinygsm:0.125`, an initial LR fraction of 0.4, and a 0.5 warmdown. All four SFT stages use fresh optimizers and strict CUDA determinism. The runner averages the two tail-25 weights into one policy before running the official evaluator and packager. Verification covers the historical packaged checkpoint and the weight-export step with saved ingredients. Full from-scratch GPU training remains unmeasured.

## Observed spread

| W41b replicate | SFT seeds | Official validation |
|---|---|---:|
| split2-r01 | 101, 102 | 48.88% |
| split2-r02 | 201, 202 | 47.28% |
| split2-r03 | 301, 302 | 47.11% |
| Mean and sample SD | Three disjoint seed pairs | 47.76% ± 0.97 pp |

All three soups shared the archived W2 base. The **0.97 pp** sample SD measures reruns across disjoint SFT seed pairs on that fixed base. The [48.60% W38 single lineage](../submission-best/README.md) came from a three-seed panel on the fixed seed-123 base with mean **45.40%** and SD **2.83 pp** at tail 100. The W2 six-seed `stack512-short` panel was **41.62% ± 1.92 pp** at tail 100. These panels describe validation spread across SFT seeds under their respective base and recipe. Full-rebuild spread and hidden-suite performance remain unmeasured.
