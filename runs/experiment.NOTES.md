# Selected W53 code-only RL submission

[The canonical runner](experiment.sh) rebuilds the W53 code-RL candidate from the catalog. It is copied from [the verified W53 runner](experiment-rl-code.sh) and packages with **`--runner runs/experiment.sh`**. [The W59 split2-t50 runner](experiment-split2-t50.sh) remains the fallback.

The selected archived W53 r02 policy scored **53.1011%** on all 638 official validation items. Its subset scores were Arithmetic 84.00%, GSM8K Easy 44.22%, Python Math 71.00%, and MBPP Easy 13.19%. The **seven-replicate** W53 code-RL panel averaged **51.43%** (SD **1.69 pp**) versus 44.55% in its matched no-RL controls. The +6.88 pp paired improvement had an item 95% interval of [+5.54, +8.21] pp. The panel includes the gated r03 and four extensions at a 39M-token target. The selected r02 used a 40M-token target. [W53 panel](rl-soup/RESULTS.md) · [Selected package](submission-rl-code/README.md)

The canonical-runner repack verified the published weights, model metadata, tokenizer, and data manifests against the archived package before installing the new runner. The fresh one-GPU packaged evaluation (`5287335`, kl001) reproduced **53.1011%** and **OK, within budget**. [Evaluation receipt](submission-rl-code/evaluation.json)

| Stage | Seeds | Updates / horizon | Recorded compute |
|---|---|---|---:|
| Shared W2 d14 pretraining | 42 | 4,737 / 4,737 | 2,830,116,177,932,451,840 |
| Two stack512 parents | 53201, 53202 | 457 / 716 each | 102,387,831,959,715,840 |
| Two short tails | 53201, 53202 | 25 / 150 each | 5,601,084,899,328,000 |
| Stock code-only RL | Stream 1234, per-item/step sampling | 841 archived updates | 60,340,073,734,642,040 |
| **Recorded cumulative FLOPs** | | | **2,998,445,168,526,137,856** |

The RL ledger records 40,014,516 code tokens and zero math tokens. Its measured FLOPs split into 10,953,893,319,883,640 rollout and 49,386,180,414,758,400 policy-gradient FLOPs. The stored cumulative ledger reflects floating-point summation of the stage records. Its strict headroom is 1,554,831,473,862,144 FLOPs. The canonical runner audits measured RL checkpoints before packaging.

| Archived stage | SHA-256 |
|---|---|
| W2 base | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` |
| Parent 53201 | `640d12c162bfc090a875297c4428bc4277261e623e4d449ca5de65a9bf9f9c86` |
| Tail 53201 | `31c5c239caee14dd795e6caff9e832d4d0379334ea1e5f70d62b4303d62d0765` |
| Parent 53202 | `ce7a8aeeb99bb7d80805dcab3437f9d439be4bf0cf5098117c370521df7b264b` |
| Tail 53202 | `cc863088a0eb987e1eb1ad986ae04a217b71eb34e7f71d15293bbceb269bc83d` |
| Uniform FP64 starting soup | `9498626d80d3f6bf36114f3e053f1ac4c935d734f9de4ca9fb7504d5937e499c` |
| Packaged W53 r02 policy | `c3cdb4c96aeccbca428a4d4138083437442f7e071144f2f78b1a837a8b5b56bb` |

## Reproducibility

The two independent policy replays started from the **frozen W2 base**, on separate L40S nodes. Replay A matched both parents, both tails, and the starting soup byte for byte. It diverged during RL and scored **50.8016%**. Replay B first diverged at SFT parent 53201 and scored **50.4324%**. Both passed the strict measured budget, and neither reproduced the archived policy SHA-256. The sampler seeds are explicit, but the available logs do not identify the operation behind the observed numerical divergence. [Replay audit](repro-rl-code/RESULTS.md)

Kuma job **5272745** completed W2 pretraining from random initialization with the frozen corpus and tokenizer. It produced step-4,737 SHA-256 `356db031070201814bd33ed0441b5e7f8dc93dca468f9d2d598f3a2391cbd697`, compared with archived SHA-256 `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e`. The pretraining ledgers and final loader cursors matched. [W2 pretraining replay](repro-split2-t50/pretrain/RESULTS.md)

The most direct observed rerun estimate is **48.96%**. Job **5310078** built and officially evaluated the canonical W53 policy from the rebuilt W2 checkpoint. The seven-replicate **51.43%** mean (SD **1.69 pp**) provides historical recipe context on archived W2. The rebuilt-base score is one observed outcome. The two jobs reused the prepared corpus and tokenizer, so a regeneration of those inputs remains unverified. [Cold-start-base result](repro-rl-code/RESULTS.md#cold-start-base)

```bash
NPROC=4 NANOCHAT_BASE_DIR="$(mktemp -d)" SUBMISSION_DIR=submission-rl-code bash runs/experiment.sh
```
