# W24 pretraining data budget

**Both data-budget interventions trailed the freshly trained W2-recipe control at the prespecified tail-75 endpoint.** Control averaged **38.93%**, Quality scored **32.03%** (**−6.90 pp**, paired item 95% CI [−9.03, −4.79], paired SFT-seed 95% CI [−11.42, −2.38]), and Fresh scored **33.11%** (**−5.82 pp**, paired item 95% CI [−7.99, −3.61], paired SFT-seed 95% CI [−20.37, +8.72]). Neither arm met the +5 pp screen threshold; both lost primarily on Arithmetic (−26.50 pp and −16.00 pp). Max lineage FLOPs is 2.999941072080077e18 (within 3e18).

W2 repeated FineMath and CodeParrot on every rank. The four-rank replay counted **391,497,728 FineMath** and **120,864,768 CodeParrot** loss positions supplied by documents fetched on their second traversal. Together they supplied **20.63%** of W2's 2,483,552,256 loss positions. W2 fetched FineMath and CodeParrot at about 40% each, while their packed loss shares were **46.87%** and **18.50%**. CodeParrot's long documents and the 1,025-token packed-row capacity explain why its fetched share alone overstates its use in the loss.

## W2 token and catalog audit

| Source | Train documents | Full BPE+BOS pool | Pool capped at 1,025 per document | Catalog shards used / available | Unused shards |
|---|---:|---:|---:|---:|---:|
| FineWeb | 4,182,360 | 2,891,199,617 | 2,058,938,394 | 4 / 15 | 11 |
| FineMath-4+ | 1,044,790 | 1,730,421,164 | 823,418,755 | 10 / 64 | 54 |
| CodeParrot-clean | 381,692 | 1,925,261,747 | 359,518,930 | 8 / 10 | 2 |

| Source | Fetched BPE+BOS | Effective fetch epochs | Packed loss positions | Packed loss share | Loss positions from repeat-epoch documents | Final loader epoch by rank |
|---|---:|---:|---:|---:|---:|---|
| FineWeb | 1,304,318,150 | 0.45113 | 860,002,201 | 34.63% | 0 | 1, 1, 1, 1 |
| FineMath-4+ | 2,608,938,423 | 1.50769 | 1,164,120,985 | 46.87% | 391,497,728 | 2, 2, 2, 2 |
| CodeParrot-clean | 2,610,072,178 | 1.35570 | 459,429,070 | 18.50% | 120,864,768 | 2, 2, 2, 2 |

The tokenizer census reads the exact historical Parquets and counts each BOS once per document. Every stored training document had a distinct exact-text SHA-256 within its source, so the full-pool column is also the exact-text distinct-document token capacity. The fetch ratio divides tokens read into the packing buffer by the stored one-pass pool. It includes discarded suffixes and documents still in the buffer at the final update. The cap is an upper bound on prefix positions retained in a single traversal. Loss positions come from packed targets after excluding the first token of each packed row. “Repeat epoch” tracks the document's traversal, so a prefix exposed after a longer second-pass crop can contain newly exposed positions.

The length-only replay uses the archived rank sharding, 128-document fetch batches, per-rank 1,000-document packing buffer, source deficits and earliest-insertion tie-breaking. Replay matched the exact rank-zero fetched counters and source file, row-group and epoch cursors at updates 1,000, 2,000, 3,000, 4,000 and 4,737. Checkpoint cursors include one prefetched microbatch. The table stops at the last trained microbatch across all four ranks and its packed counts sum to the ledger's global position total. [Replay receipt](evidence/w2.json)

## Design

| Arm | FineWeb, 20% fetched | FineMath, 40% fetched | CodeParrot, 40% fetched |
|---|---|---|---|
| Freshly trained control | W2 corpus | W2 10-shard corpus | W2 8-shard corpus |
| Fresh | W2 corpus | Unranked catalog shards 0–19 | Unranked catalog shards 0–9 |
| Quality | W2 corpus | Highest-scoring quarter of eligible distinct documents from catalog shards 0–9 | W2 8-shard corpus |

Fresh targets broader coverage at the same training budget. At W2's measured fetch demand, the FineMath expansion is sized to fit about one pass. CodeParrot has only two unused shards, so extending it can reduce the fraction recycled while retaining some repetition. Its lower packed share makes the after-packing counts important when interpreting changes. Fresh changes both sources and reorders their documents during the expanded build. Any result is an effect of that complete data recipe.

The Quality arm uses descending original FineMath `score`, with ascending SHA-256 of document text as the tie-break. It concentrates the same nominal 40% math fetch share on higher-rated pages, increasing their exposure in packed contexts. Catalog quality provides a different signal from W17's arithmetic-density score and W18's code-style score. The comparison measures the joint effect of ranking and increased repetition at the fixed mixture.

The Quality build selected 261,183 of 1,044,732 eligible distinct catalog documents. The selected scores span 4.21875–5.125. Decontamination and the holdout split leave **259,180 training documents and 453,572,030 BPE+BOS tokens**. [Quality selection and capacity receipt](evidence/finemath_w24_quality.json)

The CPU replay over the finished corpora projects **5.837 FineMath fetch epochs** for Quality, with **948,361,216 FineMath loss positions from repeat-epoch documents**. Fresh projects **0.752 FineMath fetch epochs**, with zero repeat-epoch math positions. Its expanded CodeParrot pool projects **1.124 fetch epochs** and **51,147,776 repeat-epoch code loss positions**, compared with W2's 120,864,768. These are deterministic loader projections at the configured budget. The training receipts and validation results are pending. [Candidate exposure replay](evidence/projections.json)

The new corpora use catalog readers and the course `build_source` pipeline through `scripts.prepare_data`. Each source is streamed as one logical part, preserving the raw documents and avoiding the inter-part buffered-spill bug observed by W17/W18. The pipelines exclude normalized matches to the original W2 BPB documents and named benchmark references, and run standard validation decontamination. The expanded CodeParrot build reuses W18's overlap index as an exclusion filter. Every built output document is checked against the admitted catalog-text digest set. Ranking uses only the public FineMath metadata, and data-selection FLOPs are zero.

The matched control starts from scratch with the exact frozen W2 data. [W22's variance audit](../variance-audit/RESULTS.md) found a material gap between historical and rebuilt lineages despite matching data and hyperparameters. The W24b expansion places the control, Quality and Fresh, in that order, in one allocation on the same four L40S GPUs. All three use seed 42 for pretraining and the same deployed SFT wrapper with seeds 1, 2 and 42. Historical W2 is an additional reference.

Each base uses d14, full attention, seed 42, four L40S ranks, global batch 512, sequence length 1,024, microbatch 32, 4,737 updates and warmdown 0.25. The course trainer runs through an adapter that saves exact rank-local cursors, document buffers, prefetched tensors and RNG state alongside model and optimizer checkpoints. A restart selects the latest complete save. The CPU smoke matched original inputs, targets and cursors for 64 fresh and 96 resumed microbatches per rank. The base ledger forecast is **2,830,116,177,932,451,840 FLOPs**. The unchanged SFT parent uses 1,416 updates on its 2,220-step schedule with LR fraction 0.8. The tail uses 100 updates on its 150-step schedule with LR fraction 0.4. The tail-100 lineage is **2,999,941,072,080,076,800 FLOPs**.

## Jobs and provenance

Scratch root on Jed and Kuma is `/scratch/bche/cs433-pretrain-data-budget-w24-8228aa97`.

| Cluster | Job | Work |
|---|---|---|
| Jed | `42634162` | Initial audit failed because Jed's frozen FineWeb directory lacked the training Parquets |
| Jed | `42634404` | Successful four-rank audit with SHA-256-verified FineWeb transfer |
| Jed | `42635288` | Successful exact-text distinct-document census and repeated checkpoint replay |
| Jed | `42634402` | Quality corpus passed membership verification and census. The allocation was stopped when its subsequent FineMath build overlapped a second writer |
| Jed | `42635423` | Superseded expanded FineMath build |
| Jed | `42635425` | Expanded CodeParrot build and audit completed |
| Jed | `42635734` | Expanded FineMath build timed out while writing the shuffled corpus on shared storage |
| Jed | `42635736`, `42635958` | Stage and projection cancelled by the unmet dependency |
| Jed | `42643315`–`42643317` | First local-disk retry stopped at the stale ownership marker left by the timeout. Its dependent jobs were cancelled |
| Jed | `42643324` | Expanded FineMath build and audit completed on node-local NVMe in 23m 43s |
| Jed | `42643325` | Checksum and archive stage completed |
| Jed | `42643326` | Four-rank Fresh and Quality CPU exposure projections completed |
| Kuma | `5236867` | Archived cold-control SFT cancelled while pending when the design switched to a new control |
| Kuma | `5237123`, `5237125`, `5237127` | Original two-arm allocation and SFT arrays superseded before any task started |
| Kuma | `5238681` | COMPLETED (`0:0`, 05:52:48): Control, Quality and Fresh in sequence on four L40S GPUs |
| Kuma | `5238683` (`0–2`) | COMPLETED (`0:0`, 31–32 min each): Control SFT, seeds 1, 2 and 42 |
| Kuma | `5238685` (`0–2`) | COMPLETED (`0:0`, 31–32 min each): Quality SFT, seeds 1, 2 and 42 |
| Kuma | `5238687` (`0–2`) | COMPLETED (`0:0`, 31–32 min each): Fresh SFT, seeds 1, 2 and 42 |

The three corpus manifests, membership receipts and archive checksums passed on Kuma. After staging, the replacement allocation became eligible at **18:12 CET on December 8**. Slurm reported it pending on priority with no start time. Based on W2's measured base duration, allow about six hours for the three bases after the allocation starts, then SFT runtime and queueing. The Slurm limits are 16 hours for pretraining and 90 minutes per SFT task. The SFT arrays require successful completion of all three bases. W24b's compute preflight matched the original W24 preflight byte for byte. [Kuma queue receipt](evidence/w24b-queue-receipt.psv) · [Jed job receipts](evidence/w24b-jed-receipts.psv) · [Corpus fingerprints](evidence/variants.json) · [Compute preflight](evidence/preflight.json)

## Results

Common held-out BPB uses the same W2 held-outs and 10,485,760 ordered positions per source for each base.

| Base | FineWeb BPB | FineMath BPB | CodeParrot BPB | Official tail 50 | Official tail 75 | Official tail 100 |
|---|---:|---:|---:|---:|---:|---:|
| Historical W2 | 1.029535 | 0.681865 | 0.443802 | 38.04% | 39.55% | 38.31% |
| Freshly trained control | 1.029539 | 0.681622 | 0.444101 | 35.48% | **38.93%** | 37.33% |
| Quality | 1.035330 | 0.767918 | 0.447125 | 31.36% | **32.03%** | 31.15% |
| Fresh | 1.029045 | 0.680200 | 0.450962 | 34.32% | **33.11%** | 34.56% |

### Paired official changes in percentage points

| Contrast | Tail | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `quality − control` | 50 | -4.12 | [-6.32, -1.94] | [-15.24, +7.00] | -19.33 | +4.08 | -2.33 | +1.10 |
| `quality − control` | **75** | **-6.90** | [-9.03, -4.79] | [-11.42, -2.38] | -26.50 | +2.72 | -3.83 | +0.00 |
| `quality − control` | 100 | -6.19 | [-8.50, -3.84] | [-21.69, +9.31] | -28.00 | +4.08 | -0.83 | -0.00 |
| `fresh − control` | 50 | -1.16 | [-3.39, +1.13] | [-3.13, +0.80] | -5.83 | +1.81 | -2.83 | +2.20 |
| `fresh − control` | **75** | **-5.82** | [-7.99, -3.61] | [-20.37, +8.72] | -16.00 | -1.59 | -5.33 | -0.37 |
| `fresh − control` | 100 | -2.78 | [-5.08, -0.42] | [-11.44, +5.89] | -10.17 | +3.40 | -6.17 | +1.83 |
| `control − W2 historical` | 75 | -0.62 | [-2.81, +1.60] | [-10.59, +9.35] | -5.00 | -0.45 | +3.33 | -0.37 |

### Validation-selected peaks

- Historical W2: best three-seed mean 39.55% at tail 75; best individual checkpoint 41.28% at tail 50, SFT seed 2.
- Control: best three-seed mean 38.93% at tail 75; best individual checkpoint 43.88% at tail 75, SFT seed 42.
- Quality: best three-seed mean 32.03% at tail 75; best individual checkpoint 37.83% at tail 50, SFT seed 42.
- Fresh: best three-seed mean 34.56% at tail 100; best individual checkpoint 38.46% at tail 100, SFT seed 1.

Tail 75 is the prespecified primary endpoint. Each candidate has one base comparison and shares the W24 control. Items are resampled within their official subsets while maintaining pairings across SFT seeds. The seed intervals condition on these base checkpoints.

## Reproduction

On Jed, `runner/audit-jed.sh` consumes the archived W2 metadata and transferred FineWeb snapshot. Run `runner/prepare.sh SOURCE` once for each source name in `build.py`. The pipeline builds and audits on node-local storage, then publishes the verified corpus to shared scratch. Run `runner/prepare.sh stage` after the three builds pass. Staging writes per-file and archive checksums through the shared home transfer directory. On Kuma, `runner/submit.sh preflight` verifies the course, tokenizer, SFT artifacts, budget and resume stream. `runner/submit.sh screen` stages the checked variants and submits one allocation with three bases and three dependent SFT arrays.

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-data-budget-w24-8228aa97/runner/collect.sh'
```

The command writes the report to `/scratch/bche/cs433-pretrain-data-budget-w24-8228aa97/results.md` and prints it. It includes partial BPB and marks incomplete SFT arrays pending until all three seeds have saved their official evaluations.
