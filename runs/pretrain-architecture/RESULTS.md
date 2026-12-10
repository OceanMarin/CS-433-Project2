# W35 d14 architecture at matched FLOPs

**Pilot and full pretraining completed (`soft-qk` selected); strict W34 stacked SFT relaunched (`5259751` screen, `5259753` gate, `5259755` conditional extend).** `soft-qk` won the four-arm pilot screen (weighted BPB 0.835549 vs 0.838942 for `w2`), and both full 4,737-update bases (`5240555` `w2` and `5240559` `soft-qk`) completed at `2,830,116,177,932,451,840` FLOPs each. The original SFT arrays (`5240557` and `5240561`) failed at launch (`exit 2:0`) because `sft.sh` passed `--run dummy` after `torchrun` without `--`, causing `torchrun: error: ambiguous option: --run could match --run-path, --run_path`. The relaunched SFT uses `--` before `launch.py`, `--run=dummy`, strict W27 deterministic mode, and the W34 stacked recipe (tails **25** and **75**) on seeds **1, 2, 42**, with an automatic gate to extend to seeds **3, 4, 5** only if `soft-qk` leads `w2` by at least **+1.0 pp** mean at either tail. No official validation score is available yet.

## Design

All arms start from seed 42 with 14 layers, width 896, seven 128-dimensional Q and KV heads, full attention, context 1,024 and a global batch of 512 sequences. The corpus and source weights are W2's 20/40/40 FineWeb, FineMath and CodeParrot. Each runs on four L40S GPUs with 32 sequences per rank and four gradient accumulation microsteps. W2's Muon and AdamW settings, 40-step warmup and 25% warmdown apply to every arm.

| Architecture | Change | Rationale |
|---|---|---|
| `w2` | ReLU² with inner width 3,584, seven separate value embedding tables, Q and K each scaled by 1.2 after RMS normalization | Contemporaneous control |
| `swiglu` | One fused input projection produces a gate and value of width 2,368 each. SiLU gates the value before projection back to width 896. | Input-dependent channel gating changes how the model composes features while keeping the MLP matrix budget within 0.9% of W2. |
| `shared-ve` | One value embedding table feeds the same seven layers, each with its original learned gate. The lookup is reused within each forward pass. | Sharing pools gradient signal for a token across layers and gives rare tokens more uses per learned vector. It tests whether the separate tables are useful at this token budget. |
| `soft-qk` | Q and K each use unit scaling after RMS normalization. The net logit multiplier falls from 1.44 to 1.00 relative to standard scaled dot-product attention. | Softer attention gives more weight to context outside the strongest keys, which may help code and mathematical prose that depend on multiple positions. |

The sliding-window candidate was excluded because the baseline SDPA fallback uses a dense mask for short windows. That path gives no basis for budgeting the skipped matmuls on L40S. All tested arms retain full attention and use the frozen attention backend selection.

## FLOPs and throughput

The estimates retain the course convention for counted matmuls. Let M be the number of structurally counted linear weights. Training uses `6M + 12 × 14 × 896 × 1024` FLOPs per position. The stock prefill estimate for T ≤ 1,024 is `2MT + 4 × 14 × 896 × T(T+1)/2`. A decode step at context C ≤ 1,024 uses `2M + 4 × 14 × 896 × C`. The inherited functions handle longer prompts and context as in W2. The stock FLOP checker measures dense SDPA and therefore counts the masked triangle in its prefill measurement.

| Arm | Parameters | M | Training FLOPs/position | Prefill FLOPs at 1,024 | Decode FLOPs at 1,024 | Positions affordable at W2's pretraining FLOPs | Estimated four-GPU positions/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| w2 | 399,114,882 | 164,233,828 | 1,139,543,640 | 362,683,244,544 | 379,847,880 | 2,483,552,256 | 350–380k |
| swiglu | 398,312,066 | 163,431,012 | 1,134,726,744 | 361,039,077,376 | 378,242,248 | 2,494,094,893 | 320–370k |
| shared-ve | 222,954,114 | 164,233,828 | 1,139,543,640 | 362,683,244,544 | 379,847,880 | 360–415k |
| soft-qk | 399,114,882 | 164,233,828 | 1,139,543,640 | 362,683,244,544 | 379,847,880 | 350–390k |

The unmodified `scripts.check_flops` passed on CPU for every architecture at depth 4, sequence length 256, and again at the production depth and width with a shorter 128-token sequence.

| Arm | d4 train / prefill / decode relative error | d14 train / prefill / decode relative error |
|---|---:|---:|
| w2 | 0.00% / −2.17% / 0.00% | 0.00% / −0.95% / 0.00% |
| swiglu | 0.00% / −2.19% / 0.00% | 0.00% / −0.96% / 0.00% |
| shared-ve | 0.00% / −2.17% / 0.00% | 0.00% / −0.95% / 0.00% |
| soft-qk | 0.00% / −2.17% / 0.00% | 0.00% / −0.95% / 0.00% |

Throughput estimates use the archived four-L40S W2 rate of roughly 368–370k positions/s at updates 499, 999, 1,999 and 3,999. SwiGLU has more intermediate activations from its fused input projection. Shared VE removes embedding-gradient and optimizer work from six tables. Soft QK keeps the baseline shapes. The measured pilot statistic is the median logged position rate over update indices 100 through the final update.

| Arm | Pilot updates | Pilot FLOPs | Full updates | Full positions | Full pretrain FLOPs | Full lineage FLOPs at tail 100 |
|---|---:|---:|---:|---:|---:|---:|
| w2, shared-ve, soft-qk | 500 | 298,724,527,964,160,000 | 4,737 | 2,483,552,256 | 2,830,116,177,932,451,840 | 2,999,941,072,080,076,800 |
| swiglu | 502 | 298,651,654,809,452,544 | 4,757 | 2,494,038,016 | 2,830,051,637,307,899,904 | 2,999,158,674,916,638,720 |

SwiGLU pilot and full pretraining FLOPs are 0.0244% and 0.0023% below their W2 counterparts. Full steps are rounded down under both the W2 pretraining FLOP target and the 3e18 full-lineage cap. Each parent uses 1,416 updates on the 2,220 schedule with LR fraction 0.8 and mixture `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`. Each tail uses 100 updates on the 150 schedule with LR fraction 0.4 and mixture `gsm8k:16,mbpp:8,tinygsm:0.125`. All SFT updates use 98,304 input positions and a fresh optimizer as in W10b. Tails 50, 75 and 100 use the official evaluator and W5 capture. Validation-selected tail means and checkpoint peaks are reported separately.

## Pilot and screen evidence

The pilot runs use abbreviated schedules, with matched warmup and warmdown rules. The selection statistic is 0.2 times FineWeb BPB + 0.4 times FineMath BPB + 0.4 times CodeParrot BPB. The four-rank held-out probe uses 10,485,760 positions per source and checks the ordered input and target token digests and byte counts. The lowest-BPB candidate advances. The full-screen jobs both wait for all four pilot tasks and obtain the same candidate from an atomic receipt. Each pilot also runs W5 capture on the official suite to exercise checkpoint loading and standard generation. Those scores are excluded from candidate selection.

| Arm | FineWeb BPB | FineMath BPB | CodeParrot BPB | Weighted BPB | Positions/s | Official evaluator integration |
|---|---:|---:|---:|---:|---:|---|
| `w2` | 1.200248 | 0.865067 | 0.632164 | 0.838942 | 363,646 | 638/638 scored |
| `swiglu` | 1.199360 | 0.864029 | 0.630907 | 0.837847 | 356,096 | 638/638 scored |
| `shared-ve` | 1.207028 | 0.875208 | 0.643332 | 0.848822 | 385,230 | 638/638 scored |
| `soft-qk` | 1.195911 | 0.862428 | 0.628489 | 0.835549 | 363,820 | 638/638 scored |

`soft-qk` won the pilot screen with the lowest weighted BPB (`0.835549`) and advanced to full pretraining alongside `w2`.

### Full-screen BPB (4,737 updates)

| Arm | FineWeb BPB | FineMath BPB | CodeParrot BPB |
|---|---:|---:|---:|
| `w2` | 1.029846 | 0.681563 | 0.443754 |
| `soft-qk` | 1.027649 | 0.682518 | 0.444224 |

Official SFT and validation scores are pending in the relaunched W34 stacked SFT jobs below.

### Relaunched W34 stacked SFT design and verification

Both `w2` (`5240555`, SHA-256 `9e2f8541677139f64f27d06302319837c404de8e8bf5977cb5b182c568845e21`) and `soft-qk` (`5240559`, SHA-256 `0e6e7462de6d259230cde18439b54cf3f9ee916778471fc4f4d5bb3bb9cdedc2`) have identical counted FLOPs per position (`1,139,543,640`) and identical full pretraining ledgers (`2,830,116,177,932,451,840` FLOPs at step 4,737). Pre-submission checks passed on Kuma:
- `scripts.check_flops` passed for both `w2` and `soft-qk` (`0.00%` train/decode error, `-2.17%` at d4×256 and `-0.95%` at d14×128).
- Completed `base:soft-qk:4737` loaded cleanly in the fixed `nanochat.engine.Engine` and passed both single-prompt (`generate`) and ragged batched (`generate_multi`) KV-cache decode checks.
- `torchrun --standalone --nproc_per_node=1 -- launch.py ... --run=dummy` passed `--help`-free dry argument parsing for both parent (`seq=256, stop_after=1416`) and tail (`seq=192, stop_after=75`).

Each seed uses W27 strict deterministic mode (`adapter.py deterministic`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `USE_FA3 = False`, math SDPA only) on one NVIDIA L40S:
- **Stacked parent**: `--max-seq-len 256 --device-batch-size 24 --batch-size 384 --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --save-every -1` (`2,988,738,902,281,420,800` cumulative FLOPs).
- **Tail**: `--max-seq-len 192 --device-batch-size 32 --batch-size 512 --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 75 --save-every 25 --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02`.
  - Cumulative FLOPs at **tail 25**: `2,991,539,444,731,084,800` (≤ 3e18).
  - Cumulative FLOPs at **tail 75**: `2,997,140,529,630,412,800` (≤ 3e18).

### Pending SFT results (tails 25 and 75)

#### Per-seed stacked SFT evaluations

| Architecture | Tail | SFT seed | Official | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Total FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `w2` / `soft-qk` | 25, 75 | 1, 2, 42 | Pending | Pending | Pending | Pending | Pending | ≤ 2.997140529630e+18 |

#### Paired `soft-qk − w2` contrast (paired item-bootstrap 95% CI, paired seed 95% CI, per-task deltas)

| Cohort | Tail | Official Δ | Item 95% CI | SFT seed 95% CI | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 3-seed screen (`1, 2, 42`) | 25 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 3-seed screen (`1, 2, 42`) | 75 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 6-seed panel (`1, 2, 42, 3, 4, 5`) | 25 | Conditional on ≥ +1.0 pp screen lead | — | — | — | — | — | — |
| 6-seed panel (`1, 2, 42, 3, 4, 5`) | 75 | Conditional on ≥ +1.0 pp screen lead | — | — | — | — | — | — |

The paired item interval resamples identical validation item IDs within each subset across the paired SFT predictions (20,000 draws). The paired seed interval uses the differences across SFT seeds and conditions on the two pretrained bases. Validation-selected peaks will be reported separately.

### Kuma receipts

SFT scratch root on Kuma: `/scratch/bche/cs433-pretrain-architecture-sft-w35` (reading the completed bases in `/scratch/bche/cs433-pretrain-architecture-ctx_43051ba5a858/full/` read-only).

| Stage | Slurm ID | Status / Scope |
|---|---:|---|
| Four-rank pilot array | `5240553` (`0–3`) | COMPLETED (`0:0`, 15–18 min each) |
| W2 full pretraining | `5240555` | COMPLETED (`0:0`, 01:57:15) |
| Candidate (`soft-qk`) full pretraining | `5240559` | COMPLETED (`0:0`, 01:55:37) |
| W2 fixed final SFT (superseded) | `5240557` (`0–2`) | FAILED (`2:0`, `torchrun` `--run` ambiguity) |
| Candidate (`soft-qk`) fixed final SFT (superseded) | `5240561` (`0–2`) | FAILED (`2:0`, `torchrun` `--run` ambiguity) |
| W34 stacked SFT screen (`1, 2, 42` × 2 arms) | `5259751` (`0–5%6`) | Queued (`--qos=academic -p l40s`, 1 L40S/task, 1h 40m limit) |
| Automatic +1.0 pp extension gate | `5259753` | Queued (`afterok:5259751`, 5m limit) |
| W34 stacked SFT extend (`3, 4, 5` × 2 arms) | `5259755` (`0–5%6`) | Queued (`afterok:5259753`, 1 L40S/task, 1h 40m limit; runs only if gate passes) |

Collect live SFT status and rendered per-seed / paired-CI / per-task tables with:

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-architecture-sft-w35/runner/sft_collect.sh'
```

## Reproduction and W34

Scratch root on Kuma is `/scratch/bche/cs433-pretrain-architecture-ctx_43051ba5a858`. The study pins the shared 9796ab9 checkout and verifies the frozen W10b SFT adapter, W5 capture, corpus manifests, tokenizer and official validation source hashes. Input artifacts are read-only. From a fresh study root, stage the study files under `runner/`, then run `bash runner/prepare.sh` and `bash runner/submit.sh`.

```bash
ssh kuma 'bash /scratch/bche/cs433-pretrain-architecture-ctx_43051ba5a858/runner/collect.sh'
```

W34 can register this as a `pretrain` study with control label `w2`, candidate label from `selection.json` (`swiglu`, `shared-ve` or `soft-qk`), and the collection command above. `report.py` prints seed rows and nine-column paired interval rows in the format `gate.py` consumes. Use the two full pretraining IDs and their SFT array IDs as the screen provenance.

## Submission integration

The experiment installs the selected GPT in memory before the normal checkpoint loader imports it. Training, SFT, BPB and evaluation use the same implementation. The selected architecture is serialized in every checkpoint's `model_config`. The W5 path still invokes `scripts.evaluate.main()` and the official solver with its fixed greedy decoding defaults, a 512-token limit and one model.

The CPU smoke tests used untrained two-layer, width-32 checkpoints and the frozen tokenizer. Each checkpoint was constructed to emit a terminal token immediately. The exercises verify strict checkpoint loading, prefill, solver invocation, scoring and prediction/capture output for each candidate. The trained pilot and tail checkpoints will exercise production shapes and generation on L40S. Smoke logs and the checkpoint builder are under `smoke/` in the study scratch root.

For a final submission, in the submission checkout use the exact base GPT source from the study's frozen commit and generate the normal import target before committing the submission code:

```bash
python runs/pretrain-architecture/model_variant.py "$winner" nanochat/gpt.py > nanochat/gpt.w35.py
mv nanochat/gpt.w35.py nanochat/gpt.py
python -m scripts.check_flops --depth 4 --max-seq-len 256
```

Retain the generator and log the selected variant in the runner. Extend the existing standalone `runs/experiment.sh` with the selected full update count from the table, W2 standard data build and tokenizer, and the two fixed SFT stages with the selected seed. Package the selected checkpoint with `python -m scripts.make_submission --model "sft:t-s${seed}:${tail}" --runner runs/experiment.sh --out submission/`. The grader then resolves the architecture through its regular GPT import and checkpoint metadata when running `python -m scripts.evaluate --submission submission/`. The actual packaged submission and A100 grader-equivalent dry run remain pending checkpoint selection.
