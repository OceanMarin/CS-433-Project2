# W40. Arithmetic and GSM8K Easy calculator traces

## Arithmetic taxonomy

The first 12 completed replays reproduced **7,656 of 7,656** official correctness flags. The remaining replays are pending. The 200-item denominator is fixed for every checkpoint. The collector reports both the official correct count and the mutually exclusive trace classes for each checkpoint, operation and reference sign.

| Operation | Negative reference | Zero reference | Positive reference |
| --- | ---: | ---: | ---: |
| 1dc | 1 | 0 | 12 |
| 2da | 0 | 0 | 39 |
| 2dm | 0 | 1 | 42 |
| 2ds | 14 | 1 | 22 |
| 3da | 0 | 0 | 35 |
| 3ds | 10 | 0 | 23 |
| **Total** | **25** | **2** | **173** |

The eight classes are no call, correct expression and answer, swapped subtraction operands, operand transcription, wrong operator, copy failure, multiple calls or decomposition, and calculator rejected. Expression comparison accepts operand reordering for addition and multiplication. Unclosed or empty single attempts enter the rejected class. The multiple-call class takes precedence when more than one attempt starts, including if an attempt is rejected. A lone call that submits a value or a different-length computation that evaluates to the requested answer enters the decomposition class. The copy check compares the official extracted answer to the returned value. A separate counter measures correct outputs whose trailing prose lacks a numerical answer marker, since the solver can fall back to a number already in the trace. The renderer shows high and low tail seeds with their own parents and reports mean and seed SD by stage. The comparison describes the observed paired trajectories.


Four stacked seed pairs were available at the first check. The first 25 tail updates increased both tool use and accuracy on all four. Tail seed 42 called on 188 items and solved 97, while seed 2 called on 157 and solved 125. Seed 42 produced twice as many multi-call or decomposition traces as seed 2. Seed 3 had the largest no-call count among these tails. These observations leave both tool initiation and expression construction in scope for the full comparison.

| Seed | Parent correct | Parent no call | Tail correct | Tail no call | Tail correct expression and answer | Tail multiple calls or decomposition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26 | 199 | 109 | 39 | 94 | 49 |
| 2 | 30 | 171 | 125 | 43 | 105 | 42 |
| 42 | 11 | 169 | 97 | 12 | 83 | 84 |
| 3 | 8 | 199 | 89 | 93 | 74 | 21 |
## GSM8K Easy and Python Math taxonomy

Pending the same GPU replay and CPU collection. GSM8K Easy reports call counts and distinguishes a last return equal to the reference followed by a wrong marked answer, a wrong last return copied into the extracted answer, other reasoning or answer-selection failures, absent calls, and all-rejected calls. The released items give final references, so a wrong copied return can describe a wrong final expression or an intermediate calculation selected as the answer. Per-item expressions and prose remain available for adjudication. Python Math classifications use archived official extracted code, with failed programs rechecked through the same build, memory, time and test path. Categories include syntax, runtime, wrong value, missing solution and any archived failure that passes a CPU recheck.

## Catalog census

The six-seed tail census finished with zero negative results across 26,111 visible subtraction calls and zero rows that meet the direct-computation proxy within 48 prompt tokens. The parent census is pending. The input is the frozen W2 standard-pipeline training JSONL for GSM8K, MBPP, TinyGSM and MetaMathQA. The scanner checks each source training file against its course manifest. The parent uses 256 positions, 384 rows per update and 1,416 updates with mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. The tail uses 192 positions, 512 rows per update and 25 updates with mixture `gsm8k:16,mbpp:8,tinygsm:0.125`. Both use the original seeded mixture order, 100-conversation best-fit buffer, and model input length plus one target position. Counts are over consumed rows and call occurrences, with repetitions included. The untrained prefetch is excluded. Regrouped target counts include supervised assistant tokens and exclude forced outputs.

Report columns include short prompts at 16, 32 and 48 tokens, a lexical direct-computation proxy, complete rows, tool calls with negative subtraction results, numeric operands found in question order or reverse order, marked answers matching the last return, and the MetaMathQA text and TinyGSM code styles. Numeric order is a literal-subsequence measure. Number words, units, derived operands, and semantic correspondences beyond exact numerals require manual inspection. Answer-copy counts use completed targets with a marked final and visible last return.


| Source | Consumed rows | Assistant targets | Short prompts at 16 / 32 / 48 tokens | Tool rows | Non-tool style rows |
| --- | ---: | ---: | --- | ---: | ---: |
| GSM8K | 58,063 | 5,111,323 | 6 / 3,245 / 21,121 | 57,071 | — |
| TinyGSM | 19,576 | 2,265,663 | 0 / 17 / 2,553 | 0 | 19,569 with visible `def solution(` |
| MBPP | 1,745 | 140,964 | 0 / 49 / 759 | 0 | — |

Among 154,249 tail calls with at least two literal numeric operands, 32,134 had those operands in question order and 11,006 matched reverse order only. Among 37,320 completed targets with a marked answer and visible last return, 35,673 matched that return. These are occurrence counts pooled across the six actual tail schedules.
## Design and intervention gate

The replay calls the official solver and evaluator over all 638 items in their original order and batches. A study-local observer records the generation token IDs, terminal marker, forced positions and calculator returns through the same engine. The official flags and outputs are compared by item ID. Six early parent checkpoints without archived official outputs get independent uninstrumented official scores on the same allocation. The other 20 checkpoints use archived SFT prediction receipts.

The replay covers all six W34 stacked tails at update 25, their six update-1,416 parents, the 12 same-array old-control endpoints, and both W37 stacked tail controls at update 75. Checkpoint paths and prediction receipts are frozen in `checkpoints.tsv`. The early W34 tails use the SFT-start receipts from W25b and their saved SFT weights. The W34 fresh trio uses the original W34 SFT-only tail-25 receipts and staged stacked weights under `/scratch/bche/results/checkpoints/sft/`. The local catalog CSV had no W34 entries, so the preflight resolved the published run paths and staged copies directly. The W37 checks use its saved strict-mode controls.

An intervention remains pending diagnosis. W26's GSM8K and MetaMathQA additions at tail 75 lost 2.85 and 3.86 overall points. Their higher call coverage came alongside lower conditional accuracy and lower multiplication accuracy. W17 screened arithmetic-dense pretraining. W40 launches replay and census before deciding whether the remaining errors have corresponding exposure in unchanged catalog rows. No training arm has been submitted. Any follow-up requires a strict same-array stacked control from W2 with seeds 1, 2, 42, 3, 4 and 5, tail 25 primary, 50/75/100 secondary, and all four subsets reported. The matched stacked schedule has a tail-100 lineage of 2,999,941,072,080,076,800 FLOPs.

## Jobs and verification

At the live check, Kuma had completed 12 corrected replay tasks and retained the remainder in its queue. Slurm projected the next starts from 21:50 CET on December 9, with the rest dependent on L40S availability. Jed had completed the tail census and started the parent census. The study scratch root is `/scratch/bche/cs433-arith-trace-ctx5420e483` on both clusters. It contains different artifacts on Kuma and Jed.

| Job | Cluster | Purpose |
| --- | --- | --- |
| `5251132` | Kuma | Official checkpoint replay. Tasks 4–25 use up to four concurrent L40S cards. |
| `5251166` | Kuma | Recovery for tasks 0–3 of the replay. |
| `42684423` | Jed | CPU catalog packing audit for the parent and tail. |

The local preflight parsed all 200 Arithmetic prompts, exercised all eight classes on targeted cases, and checked packing counts on a two-row fixture. The Kuma preflight checked the frozen evaluator hashes, all 26 model and metadata paths, archived evaluator settings and the observation anchors. Each staged seed 3, 4 and 5 tail file was byte-identical to the original W34 checkpoint. The later W34 tail extension has different weights at these three endpoints, so the manifest uses the original W34 SFT-only receipts and their same-array controls. Jed verified the transferred tokenizer, manifests and every train and validation file byte-for-byte against the Kuma hashes. The loader observer passed its small fixture in the Jed environment.

The initial queued replay `5251126` was superseded before execution after the archive check identified RL endpoint receipts in the early-tail reference paths. Its replacement uses the SFT-start receipts. The first four tasks of `5251132` stopped at the runner integrity check while the runner was being restaged. They were resubmitted as `5251166`. The GPU integrity list now covers the replay dependencies and manifest. Kuma's academic QoS requires a GPU allocation, so the catalog work moved to Jed's CPU academic partition.

## Collection command

After the replay arrays settle, run this command from the repository root in PowerShell. It verifies all 26 trace files are present, stages checksummed copies for Jed, and submits the taxonomy renderer with a dependency on the catalog census.

```powershell
pwsh -File runs/arith-trace/collect.ps1
```

Read the render after that Jed job settles.

```bash
ssh -J kuma bche@jed.hpc.epfl.ch 'cat /scratch/bche/cs433-arith-trace-ctx5420e483/report.md'
```

Kuma keeps the full streams under `traces/`. Jed writes the item-level classifications under `taxonomy/` and the catalog receipts under `census/`. The staged transfers are under `/work/cs-433/team_test/bche/cs433-arith-trace-ctx5420e483-transfer`.