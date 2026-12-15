# W68 pretraining-seed sensitivity

**Complete.** Across the five tested bases, the canonical W53 policy scored **47.66% on average** (sample SD **4.60 pp**). That is **3.77 pp below** the historical seven-replicate mean on archived W2, **51.43%** (SD **1.69 pp**). New initialization seeds 1–3 scored **50.33%**, **43.98%**, and **41.94%**, with mean **45.42%** and sample SD **4.37 pp**. The five-base comparison includes the validation-selected archived W53 r02 result and one observed policy per tested base. [Historical W53 panel](../rl-soup/RESULTS.md)

## What changes

The [study-local entry point](seeded.py) calls the ordinary `compute_init`, then reseeds the Torch CPU and current CUDA generators with the same seed on all four ranks before model initialization. Torch initialization is the only intentional seed change. The data loader does not consume that RNG. It reads fixed parquet shards in order, strides row groups across the same four ranks, deterministically refills sources against target token shares, and uses deterministic best-fit packing. The prepared corpus and tokenizer are shared read-only. The verifier checks model configuration, source fingerprints, mixture, and terminal loader cursor against both seed-42 references. The experiment does not attribute all differences to initialization because numerical rerun variation already produced two distinct seed-42 bases.

The canonical W2 recipe uses d14, 4,737 updates, batch 512, sequence length 1,024, microbatch 32 per GPU, and the 20/40/40 FineWeb/FineMath/CodeParrot mixture. Each new base must log **2,830,116,177,932,451,840 FLOPs**. The canonical `run_policy` reuses the fixed 53201/53202 SFT seeds, 457-update parents, 25-update tails, FP64 soup, and stock 40M-code-token RL target. Each policy uses one GPU, audits every saved RL ledger against the exact cap, and scores only the final package through `scripts.evaluate --submission`.

## Jobs and collection

| Pretraining seed | Four-GPU pretraining | One-GPU policy |
|---:|---:|---:|
| 1 | `5311102` | `5311103` |
| 2 | `5311104` | `5311105` |
| 3, original | `5311106` (failed before launch) | `5311107` (cancelled after its dependency failed) |
| 3, course filesystem retry | `5325938` (quota failure) | `5325939` (cancelled after its dependency failed) |
| 3, scratch retry | `5328643` (completed) | `5328644` (completed) |

The original pretraining jobs used a serial `afterok` chain. Seeds 1 and 2 completed both stages under `/scratch/bche/cs433-pretrain-seeds-5377434-w68`. Seed 3 stopped on `kl019` after one second with status `0:53`, before writing Slurm logs or creating a training directory. Follow-up probes on December 14 found `kl019` drained and new file creation in the scratch study directory failing with `No space left on device`. The available records do not establish which condition interrupted launch.

The first retry reached step-zero validation on `kl001` before the course filesystem reported a disk quota error. It produced no checkpoint. A subsequent scratch probe successfully allocated and released a 36 GiB test file, while a 16 MiB write on the course filesystem still hit its quota. The second retry returned to the original scratch root, kept the same recipe, and excluded `kl019` for pretraining. Pretraining completed on `kl012` in 1 h 56 min 39 s, and the dependent one-GPU policy completed on `kl006` in 2 h 51 min 29 s.

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-seeds-5377434-w68/run.sh collect'
```

## Official validation

| Base | Init seed | Base SHA-256 | Base validation BPB | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Official |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Archived W2 | 42 | `bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e` | 0.84094929 | 84.00% | 44.22% | 71.00% | 13.19% | 53.10% |
| Rebuilt W2 | 42 | `356db031070201814bd33ed0441b5e7f8dc93dca468f9d2d598f3a2391cbd697` | 0.84108085 | 79.50% | 39.46% | 67.00% | 9.89% | 48.96% |
| W68 seed 1 | 1 | `e4977ee2874a74de861794dc23d77f044d1971844c216023b556c99101164e1f` | 0.84068396 | 83.00% | 44.22% | 67.50% | 6.59% | 50.33% |
| W68 seed 2 | 2 | `55f39db9f022beee21661b52c4ea0c8e2c6eb97afcee159c18bea5b9834cd02c` | 0.84034477 | 52.50% | 43.54% | 70.00% | 9.89% | 43.98% |
| W68 seed 3 | 3 | `f0d29323eb92e595dc9d9c771d73535efcebece98f8c16a60a1286720d418d7d` | 0.84101224 | 51.50% | 42.18% | 67.50% | 6.59% | 41.94% |

The five overall scores span 11.16 pp, from 41.94% to 53.10%. Arithmetic spans 32.50 pp (51.50%–84.00%), the largest subset spread. Base BPB spans less than 0.00074 across all five checkpoints. These are descriptive results on one final policy per base. The five-base SD includes policy-stage numerical variation and the selected archived result, so it does not isolate the effect of the initialization seed.

## Measured compute and policy hashes

All three new bases recorded **2,830,116,177,932,451,840 pretraining FLOPs**, and the collector verified their corpus fingerprints, mixture, model configuration, and terminal loader cursor against the seed-42 references. Every saved policy ledger stayed within the strict cap. Only the final packages were evaluated.

| Policy | Node | RL steps | Measured code tokens | Terminal sum of measured stage FLOPs | Policy SHA-256 |
|---|---|---:|---:|---:|---|
| W68 seed 1 | kl008 | 836 | 40,043,858 | 2,998,610,623,181,204,072 | `c5bc931c6bbde548ec769f74a0d1a1a5c89e7c1cfbf45a894b7acade8b401796` |
| W68 seed 2 | kl013 | 836 | 40,019,293 | 2,998,557,747,727,053,544 | `c451de51a7cbd791928475858900c106ff86efb80607823fddb14fb1559eaee8` |
| W68 seed 3 | kl006 | 837 | 40,012,889 | 2,998,580,943,358,814,760 | `690c81b6546d767a362511797a6a40f92492d459255a70cc8acfa7e33f36e582` |
