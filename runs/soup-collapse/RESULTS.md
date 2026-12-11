# Python Math collapse in weight-averaged checkpoints

**Severe Python Math failures are primarily failures to emit compilable code.** W51 r05 dropped to **21.00%** after averaging ingredients at **70.00%** and **61.50%**. It lost **69 of 97** items that both ingredients passed. W52's second split2x2 soup scored **30.00%**, with **116** syntax or indentation failures. That is a W2-based four-tail design. The three W41b W2-base split2 soups used two branches and have shown no such collapse.

## Paired autopsies

Every case uses the same 200 official Python Math IDs. The archived code output is already postprocessed by the official solver, which extracts a fenced block when one exists and accepts unfenced code. The archive therefore measures malformed **programs after extraction**. It cannot recover how frequently the model opened or closed fences. The audit classifies syntax or indentation, residual fence text, empty output, repetition, missing or incompatible `solution()`, missing returns, and print-only programs. For programs that compile and have the expected interface, the official test harness distinguishes assertion failures, runtime exceptions and timeouts. The archived per-item verdict remains authoritative.

| Case | Soup Python Math | Ingredient Python Math | Syntax/indentation | Wrong result on replay | All ingredients passed, soup failed |
|---|---:|---|---:|---:|---:|
| W51 r05, s123 split2 | 21.00% | 70.00%, 61.50% | 126 | 32 | 69/97 |
| W51 r02, s123 split2 | 60.00% | 58.00%, 62.00% | 4 | 76 | 10/89 |
| W41b W34 pair seeds 1 and 3 (SCOUTING ONLY, not submittable) | 3.50% | 74.50%, 66.00% | 190 | 3 | 114/118 |
| W52 split2x2 r02 | 30.00% | 56.50%, 48.00%, 64.00%, 64.00% | 116 | 24 | 35/54 |
| W52 split2x2 r01 | 69.50% | 61.00%, 55.00%, 70.00%, 66.50% | 12 | 49 | 4/81 |

These five soup failure counts are exhausted by compile errors and wrong-result assertions. The replay found no additional soup failures in the empty-output, interface, repetition or runtime categories. Wrong-result assertions cover both wrong arithmetic and other errors that produce an incorrect return value.

The r05 audit found **122** unexpected-indent errors on a `return` line. The W41b pair had **187** unindent errors, **140** on a `return` line. It emitted correct multiplication on item `python_math/xqNHNf18thgykLAa` but placed its `return result` one space to the left of the function's body. Python rejects the entire program. All **116** W52 r02 syntax failures were indentation mismatches, including 33 of the 35 items that all four ingredients passed and the soup failed. These runs used the same official solver configuration.

## Predictor screen

The CPU screen inventories the pre-existing official SFT scores with explicit ingredient metadata from the weight-averaging studies and related soup runs. The pooled analysis treats scores below 40% as severe and repeats at 55%, the W52 flag threshold. It reports descriptive AUC, with overlap across soups that share ingredients. Geometry samples four deterministic 128-value windows per floating-point tensor and scales squared contributions by tensor size. This estimates relative L2 and cosine distances without streaming every model file. Ingredient disagreement uses the fraction of item IDs where correctness or the extracted code differs, averaged across ingredient pairs.

Final collection covered **219 direct averages** plus two W52 post-average-tail receipts. **23** direct averages scored below 40%. Pooled maximum relative L2 had **0.863** AUC for scores below 40%, and mean cosine distance had **0.843**. Maximum relative L2 fell to **0.400** within s123 split2. Its collapsed r05 pair had **45.40%** estimated relative L2, within the five healthy pairs' **44.44–47.42%** range. W52's collapsed four-tail soup had lower mean and maximum distances than its healthy replicate. Ingredient correctness disagreement had pooled AUC **0.458** on the **105** direct averages with complete ingredient predictions. It was **34.5%** for W51 r05, within the healthy range **26.5–40.5%**. These signals do not support a universal pre-average gate.

The post-average syntax canary uses the first 24 Python Math IDs ordered by SHA-256 and counts programs that fail compilation. Its outcome is official accuracy on the other 176 IDs. The threshold of at least six compile failures marked **25/25** severe held-out collapses and **10/194** other soups, with AUC **0.998**. At the 55% held-out cutoff the same rule marked **35/40** failures and **0/179** other soups, with AUC **0.981**. This is a retrospective check on overlapping recipe panels and one validation distribution. W51d prospectively applied the same rule to 24 frozen TinyGSM prompts held out from its own SFT. All 12 soups were negative on both catalog and validation checks, so that panel tests agreement on healthy cases only. [W51d catalog canary](trunk/RESULTS.md)

## Mitigation diagnostics

W52 already measured a budgeted post-average-tail contrast. Its r02 parent average rose from **10.50%** to **67.00%** Python Math after the fixed 25-update tail, and syntax failures fell from **173** to **2**. Its r01 counterpart moved from **73.50%** to **67.00%**. The two complete parent-soup recipes averaged **41.52% overall** at **2,999,829,050,382,090,240 FLOPs**. This shows a short tail can repair particular samples and needs more recipe-level evidence before adoption. Appending a tail to W51 split2 exceeds its ledger. A prospective repair would have to reserve those updates before training.

All three tasks of Kuma array `5268627` completed with exit status `0:0`. Tasks 0 and 1 evaluated all eight W52 tails used in the paired autopsies. Task 2 evaluated both preset 75/25 directions for W51 r05. Each interpolation includes both lineages in its **2,999,941,072,080,076,800 FLOPs** ledger.

| W51 r05 weights, seeds 5501 / 5502 | Overall | Python Math | Python Math compile failures |
|---|---:|---:|---:|
| 50% / 50% | 37.06% | 21.00% | 126/200 |
| 75% / 25% | 44.44% | 64.00% | 3/200 |
| 25% / 75% | 47.27% | 59.00% | 12/200 |

Both off-center weights sharply reduced compile failures on this selected pair. These post-hoc diagnostics support a midpoint-specific failure in r05. A prospective recipe would fix its interpolation weights before training and test independent replicates. The shared-trunk follow-up likewise evaluated a fixed recipe prospectively. It improved the matched s123 mean, and neither trunk soup panels nor their matched controls had a Python Math collapse. [W51d shared-trunk results](trunk/RESULTS.md)

The collector writes the per-item audit, geometry and disagreement table, and rendered report in `/scratch/bche/cs433-soup-collapse-w51/analysis/`.

```bash
ssh kuma 'bash /scratch/bche/cs433-soup-collapse-w51/runner/collect.sh'
```
