# CS-433 FineMath near-duplicate audit

The preregistered filter would remove an estimated **1.16% of FineMath training tokens** under the official tokenizer, including BOS. The approximate 95% interval was **0.76% to 1.56%**. Its lower endpoint fell below the preregistered 2% gate. The audit used only CPUs and no training arms were submitted.

| Measure | Result |
|---|---:|
| Verified FineMath-4+ training documents | 521,398 |
| Deterministic sampled documents | 8,192 |
| Sampled documents with a lower-ranked verified witness | 77 (0.94%) |
| Sampled tokens with BOS | 13,711,254 |
| Tokens with BOS in sampled documents the rule would remove | 159,115 |
| Estimated affected tokens in the frozen FineMath train pool | 10.13 million of 872.68 million |
| Estimated affected corpus mass at a 40% FineMath weight | 0.46% (approximate 95% interval 0.30% to 0.62%) |

The audit searched the full frozen training population for witnesses to sampled documents. The rule required two shared bottom hashes and exact Jaccard similarity of at least 0.85 on normalized five-token shingle sets. The estimate covers that rule and this five-shard build. Candidate retrieval can miss pairs that pass the Jaccard threshold. The interval reflects document sampling, and the corpus-mass projection uses the pre-packing source weight. The audit did not measure any effect on model scores or packed token exposure.

The historical unfiltered 60/40/0 arm (`5225114_0`) recorded 226,542,581 FineMath tokens and 339,612,692 FineWeb tokens in its final rank-zero loader state. FineMath accounted for **40.014% of pre-packing tokens on rank zero** and had entered epoch two. FineWeb remained in epoch one. These are actual sampled-loader counters from that checkpoint and apply to rank zero. The existing official base and fixed-SFT scores were 0.9303% and 11.3402%, with shared FineWeb BPB of 1.029584. The historical 100/0/0 scores were 1.0102% and 9.6600%, with shared FineWeb BPB of 1.007629. Both historical comparisons are retained in the [factorial results](../pretraining-factorial/RESULTS.md).

Jed Slurm job `42567486` completed in 1m 38s with exit `0:0`, 12 allocated CPUs, and zero allocated GPUs. The three training Parquets, source manifest, tokenizer files, and archive fingerprints matched the original Kuma byte checksums after transfer. The job independently verified the Parquet document content digests and the archived tokenizer fingerprints. Its sampler read only training documents. The FineMath held-out split was outside the audit population and no filtered training source was built.

The [audit summary](audit-42567486/audit.json), [sample and witness identities](audit-42567486/sample.jsonl), [Kuma input checksums](audit-42567486/kuma-inputs.sha256), and [Slurm receipt](audit-42567486/jed-job-receipt.psv) are preserved with the [protocol](PROTOCOL.md). Raw audit artifacts are also under `/work/cs-433/team_test/bche/pretraining-filter-a5c7c4a/jed-audit-42567486/` and `/scratch/bche/cs433-pretraining-filter-a5c7c4a/runner/jed-audit-42567486/` on Kuma. The Jed runner and logs remain at the corresponding Jed scratch path.
