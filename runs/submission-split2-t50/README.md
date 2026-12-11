# W59 split2-t50 submission

**Official validation score is 52.4935% on 638 items.** Two independent SFT reruns from the same frozen W2 base produced byte-identical parents, tails, and final policy on different L40S nodes. The selected policy is `76b6c0d543090114a824473a2f3e85a8810d88480299d53972486e324e1a1fd6`. Its strict ledger is **2,999,941,072,080,076,800 FLOPs**, with 58,927,919,923,200 FLOPs of headroom and no RL or model-based data-selection compute. [W59 rerun audit](../repro-split2-t50/RESULTS.md)

| Official validation subset | Items | Accuracy |
|---|---:|---:|
| Arithmetic | 200 | 88.50% |
| GSM8K Easy | 147 | 45.58% |
| Python Math | 200 | 71.50% |
| MBPP Easy | 91 | 4.40% |
| **Overall, four subsets equally weighted** | **638** | **52.4935%** |

## How the policy was made

1. **W2 pretraining.** Train a d14 Transformer from random seed-42 initialization for 4,737 updates on four L40S ranks. Use 1,024 positions, batch 512, 32 sequences per device per microbatch, matrix LR 0.02, cooldown ratio 0.25 and full attention. The nominal token mixture is 20% FineWeb, 40% FineMath-4+, and 40% CodeParrot-clean. The [catalog config](../../configs/data/fullbudget-pretrain.json) selects four FineWeb, ten FineMath-4+ and eight CodeParrot-clean shards. The fixed tokenizer is trained on the FineWeb source through `scripts.tok_train`. W59 reused this exact W2 checkpoint and tokenizer.
2. **Two independent stack512 parents.** Starting from W2 with fresh optimizers, use parent seeds 52131 and 52132. Each parent trains 708 updates on the 1,110-update LR schedule, with 512 positions, batch 192, microbatch 12, LR fraction 0.8, and mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The [parent wrapper](../submission-best/train_parent.py) rebuilds the complete-conversation view and installs packed-conversation isolation for attention, rotary positions and smear. It selected 7,100 GSM8K, 444 MBPP, 298,023 TinyGSM and 231,579 MetaMathQA training conversations before repetition.
3. **Two independent tail-50 runs.** Each tail starts from its own parent with a fresh optimizer. Seeds 52133 and 52134 use standard packing with 192 positions, batch 512, microbatch 32, mixture `gsm8k:16,mbpp:8,tinygsm:0.125`, and a 50-update stop on a 150-update horizon. LR fraction is 0.4 and warmdown ratio is 0.5. Embedding, unembedding and matrix LRs are 0.3, 0.008 and 0.02, respectively. All four SFT stages use the strict deterministic wrapper on one L40S.
4. **Uniform weight averaging.** The [exporter](../weight-averaging/export_split2.py) averages the two tail-50 state dictionaries in FP64 and casts each result back to the corresponding original dtype. The policy contains one model. The ledger unions the ingredient stages by UID and charges the shared W2 base once.

| Stage | Count × updates | Training FLOPs |
|---|---:|---:|
| Shared W2 pretraining | 1 × 4,737 | 2,830,116,177,932,451,840 |
| Independent stack512 parents | 2 × 708 | 158,622,724,348,968,960 |
| Independent tail-50 runs | 2 × 50 | 11,202,169,798,656,000 |
| **Total** | | **2,999,941,072,080,076,800** |

## Package receipts and hashes

The promoted package is on Kuma at `/scratch/bche/results/submission/w59-split2-t50-r01/`. Its policy is a hard link to the W59 rerun A policy. Its LF runner is the candidate recipe, and its policy SHA, tokenizer and official solver configuration match the evaluated package. Jobs **5270765** on `kl003` and **5270767** on `kl019` independently produced the same hashes and official predictions. Both completed with exit status `0:0`.

| Artifact | SHA-256 |
|---|---|
| Shared W2 base, step 4,737 | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` |
| Parent 1, seed 52131 | `4cba30de90b220f9bf4d7d63e019ba6925c11400081b355d13d6fe4af7f13dd2` |
| Tail 1, seed 52133 | `faaf3f37d38b68954074157054cfdf0ba3cf3832a3a6f8755b0cfeb98d6a3fc1` |
| Parent 2, seed 52132 | `47057993f50954558e7d2fd552f500dd09f7cb964fff3bbd49bf0e4b7896e0d8` |
| Tail 2, seed 52134 | `455b3b6926993aa6f462869e5126d084954748b5176f8a4fffa4f336dc1e086c` |
| Uniform FP64 soup | `76b6c0d543090114a824473a2f3e85a8810d88480299d53972486e324e1a1fd6` |
| Tokenizer parameters | `38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459` |
| Token byte counts | `39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996` |

- The official `scripts.evaluate --submission` receipt reports `OK, within budget` and scores this exact policy on all 638 validation items. [Evaluation log](evaluate.log) · [JSON receipt](evaluation.json)
- Packaging verified seven catalog source manifests. The independent ledger check verified the UID union across both ingredient histories and the strict total. [Packaging log](make_submission.log) · [Ledger check](verify-ledger.log) · [Ingredients and stage hashes](ingredients.json)
- The d14 FLOP estimator check used sequence length 256 and full attention. The archive export and repeat check record the identical policy hashes. The promoted Kuma package includes the verified `SHA256SUMS` manifest. [Estimator check](check_flops.log) · [Repeat check](export-check.log)

## Earlier scores and reproducibility limits

The archived [W52 r01 package](split2-t50-r01.json) scored **50.5632%**. It used the historical adapted trainer, while the selected W59 package uses the current trainer with built-in seed and stop controls. The earliest observable loss divergence was parent 1's second logged update. The archived and current packers emitted the same first 33 microbatches and schedule progress for each seed. The exact numerical operation responsible for the difference remains unverified. The six-soup W2 split2-t50 research panel averaged **46.19%** with **3.24 pp** sample SD. The selected 52.4935% is a single validation-selected recipe instance with two execution repeats on the same base and seeds. [Six-soup panel](../weight-averaging/w52/w52b/RESULTS.md) · [Divergence audit](../repro-split2-t50/RESULTS.md)

The W59 SHA match covers SFT, averaging, and evaluation conditional on the frozen W2 weights. Kuma job `5272745` tests fresh W2 pretraining separately. A full grader run starts with data preparation, tokenizer training and four-rank pretraining. [Pretraining replay](../repro-split2-t50/pretrain/RESULTS.md)

```bash
NPROC=4 NANOCHAT_BASE_DIR="$(mktemp -d)" SUBMISSION_DIR=submission-split2-t50 bash runs/experiment.sh
source .venv/bin/activate
python -m scripts.evaluate --submission submission-split2-t50
```
