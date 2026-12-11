# Selected split2-t50 submission

The canonical [experiment runner](experiment.sh) rebuilds the W59 split2-t50 policy from scratch. It uses the same commands as [experiment-split2-t50.sh](experiment-split2-t50.sh). The previous seed-123 single-lineage runner is preserved as [experiment-single.sh](experiment-single.sh).

**Selected official validation score is 52.4935% across 638 items.** The assessed policy is a uniform FP64 average of two 50-update SFT tails. Both branches start from the same frozen W2 d14 base and train independently. Its strict ledger is **2,999,941,072,080,076,800 training FLOPs** and includes no RL. [Package and evidence](submission-split2-t50/README.md)

| Stage | Seeds | Updates / LR horizon | Geometry | Exact FLOPs |
|---|---|---|---|---:|
| Shared W2 d14 pretraining | 42 | 4,737 / 4,737 | 1,024 positions × batch 512, microbatch 32 per rank, four L40S ranks | 2,830,116,177,932,451,840 |
| Two stack512 parents | 52131 and 52132 | 708 / 1,110 each | 512 positions × batch 192, microbatch 12, one rank | 158,622,724,348,968,960 |
| Two tails | 52133 and 52134 | 50 / 150 each | 192 positions × batch 512, microbatch 32, one rank | 11,202,169,798,656,000 |

The [data config](../configs/data/fullbudget-pretrain.json) uses the official catalog pipeline for all seven sources. The candidate trains the fixed tokenizer, then the W2 base with the [20/40/40 mixture](../configs/mixtures/fullbudget-pretrain.json). Each parent starts with a fresh optimizer and uses whole-conversation rows with isolated packing. Each tail starts with a fresh optimizer and uses standard packing. The shared base is charged once.

W59 jobs **5270765** and **5270767** reproduced every learned SFT-stage weight file, the final soup, and official predictions byte for byte across two L40S nodes, all starting from W2 SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`. The selected soup SHA-256 is `76b6c0d543090114a824473a2f3e85a8810d88480299d53972486e324e1a1fd6`. The historical W52 r01 scorer at **50.5632%** used the archived wrapped SFT trainer. Its first observable divergence was parent 1 update 2. The independent six-soup W2 tail-50 research mean was **46.19%**, with SD **3.24 pp**. [W59 fixed-base repeat](repro-split2-t50/RESULTS.md) · [Six-soup panel](weight-averaging/w52/w52b/RESULTS.md)

The fixed-base result establishes SFT repeatability on the tested stack. Kuma job `5272745` replays pretraining from random initialization using the frozen W2 corpus and tokenizer and compares the final SHA with the archived base. A cold catalog download or tokenizer rebuild remains outside this replay. [Pretraining replay](repro-split2-t50/pretrain/RESULTS.md)

```bash
NPROC=4 NANOCHAT_BASE_DIR="$(mktemp -d)" SUBMISSION_DIR=submission-split2-t50 bash runs/experiment.sh
source .venv/bin/activate
python -m scripts.evaluate --submission submission-split2-t50
```
