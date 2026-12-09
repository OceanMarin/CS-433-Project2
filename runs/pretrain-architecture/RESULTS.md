# W35 d14 architecture at matched FLOPs

**Queued on Kuma.** CPU FLOP checks passed for all four arms, and W5 capture scored all 638 official validation items through each candidate's checkpoint loader in a CPU smoke test. Trained pilot and full-screen results are pending. The primary endpoint is the official validation score at tail 75, averaged over SFT seeds 1, 2 and 42. A fresh W2-architecture base is the paired control. The historical W2 39.55% tail-75 mean is a reference.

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
| w2 | Pending | Pending | Pending | Pending | Pending | Pending |
| swiglu | Pending | Pending | Pending | Pending | Pending | Pending |
| shared-ve | Pending | Pending | Pending | Pending | Pending | Pending |
| soft-qk | Pending | Pending | Pending | Pending | Pending | Pending |

The paired item interval resamples identical validation item IDs within each subset across the six SFT predictions. The paired seed interval uses the differences at seeds 1, 2 and 42 and conditions on the two pretrained bases. A second paired pretraining seed is needed for a claim about run-to-run reliability.

### Kuma receipts

On 2026-12-08 at 21:12 CET, Slurm showed the pilot array pending for priority and the full-screen and SFT jobs pending for their expected dependencies.

| Stage | Slurm ID | Tasks and dependency |
|---|---:|---|
| Four-rank pilot array | `5240553` | Tasks 0–3 are W2, SwiGLU, shared VE and soft QK, with at most two tasks active |
| W2 full pretraining | `5240555` | After all pilot tasks succeed |
| Candidate full pretraining | `5240559` | After all pilot tasks succeed, selects the pilot BPB winner |
| W2 fixed final SFT | `5240557` | After 5240555. Tasks 0–2 use seeds 1, 2 and 42 |
| Candidate fixed final SFT | `5240561` | After 5240559. Tasks 0–2 use seeds 1, 2 and 42 |

Allow about 3–4 hours after the first pilot starts if the second pilot wave, both full runs and the dependent SFT jobs can acquire GPUs promptly. Slurm supplied no start time for the actual queued array. Logs are under `logs/` in the study scratch root.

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
