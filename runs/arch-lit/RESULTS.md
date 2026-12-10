# W47 literature-backed d14 architecture screen at matched FLOPs

**Stage A and Stage B pretraining completed; Stage B SFT arrays resubmitted and queued.** In Stage A (25% length), `canon` (`+0.006510` combined FineMath+CodeParrot BPB gain, `-0.008092` FineWeb Δ) and `bigram-hash` (`+0.013449` combined gain, `-0.001957` FineWeb Δ) passed the pre-registered BPB gate, while `gated-attn` failed (`-0.003423` combined gain). Stage B full pretraining (`w2` 4,737 steps, `canon` 4,725 steps, `bigram-hash` 4,737 steps) completed cleanly with `14/14` GPU `float32` exactness on every arm; `bigram-hash` improved CodeParrot BPB by `0.010469` and FineMath BPB by `0.003698`, and `canon` improved FineWeb BPB by `0.006642`, FineMath by `0.001852`, and CodeParrot by `0.002862`. Initial Stage B SFT arrays (`5259718`, `5259722`, `5259726`) failed at launch due to `torchrun` parsing `--run dummy` as `--run-path`; `sft.sh` is fixed (`--` before the script and `--run=dummy`), and retry arrays (`5264017`, `5264019`, `5264021`) plus `+1.0 pp` extension gate `5264023` (to extend to seeds `3, 4, 5`) are queued reusing the completed bases.

## Literature rationale

| Priority | Arm | Source | Mechanism & rationale | Decode-cache compatibility |
|---:|---|---|---|---|
| 0 | `w2` | Baseline (`nanochat/gpt.py`) | d14, width 896, 7 Q/KV heads (`head_dim=128`), ReLU² MLP (`3,584`), 7 value-embed tables, `1.2` QK norm scale, smear, backout | Native (`prev_embedding` of width 896 for smear) |
| 1 | `gated-attn` | Qiu et al., NeurIPS 2025 ([arXiv:2505.06708](https://arxiv.org/abs/2505.06708)) | Head-specific elementwise sigmoid output gate after SDPA (`y = attn(q, k, v) * sigmoid(W_g x)` before `c_proj`), using one `Linear(896, 896, bias=False)` per layer (`+11,239,424` matmul params, `+5.92%` FLOPs/token). Introduces non-linearity and query-dependent sparsity, reduces attention sinks (46.7% → 4.8% in Qiu et al.), and stabilizes training. | Stateless across tokens; trivially compatible with `kv_cache` |
| 2 | `canon` | Allen-Zhu, *Physics of LMs Part 4.1* ([arXiv:2512.17351](https://arxiv.org/abs/2512.17351)) & *Part 4.2* ([arXiv:2611.24963](https://arxiv.org/abs/2611.24963)) | Causal depthwise 1D convolution (`kernel_size=4`, residual `x + conv(x)`) at Canon-A (pre-attention, dim `896`), Canon-B (post-QKV projection, dim `2,688`), Canon-C (pre-MLP, dim `896`), and Canon-D (post-`c_fc`, dim `3,584`). Adds `451,584` conv params (`+0.113%` of W2) for local horizontal mixing and improved reasoning depth. | Packs the 3-step history of all 4 Canon sites per layer into `KVCache.prev_embedding` (`339,584` elements/row) |
| 3 | `bigram-hash` | modded-nanogpt PR #201 (Jan 2026) | Extra `nn.Embedding(K, 896)` with `K = 5 × 32,768 = 163,840` (`146,800,640` lookup params), indexed by `((36313 * curr) ^ (27191 * prev)) % K`, zero-masked at position 0, added after smear before `x0`. Provides direct bigram memory at 0 matmul FLOPs. | Packs `has_prev` and exact 2-byte base-256 `prev_token` encoding into `KVCache.prev_embedding` (`899` elements/row) |

Excluded arms: W35 candidates (SwiGLU, shared value embeddings, soft-QK), W19 variants (half batch, LR variations, `13×912`), multi-token prediction (hurts sub-1B models), and Abacus embeddings (conflicts with the fixed tokenizer).

## Exactness proofs (`prev_embedding` & ragged batched decode)

The fixed `nanochat/engine.py` `KVCache` carries one model-owned state tensor (`prev_embedding` of shape `(B, 1, D_packed)`) across `prefill`, `prefill_rows`, and ragged batched `generate_multi` (`MeteredLM.generate_many`).

- **`canon` state packing (`D_packed = 339,584`):** Concatenates `[x_smear (896), layer_0..13 × {h_a (3×896), h_b (3×2688), h_c (3×896), h_d (3×3584)}]` along the last dimension. `CanonLayer` computes an explicit fixed-order shifted multiply-add (`w[0]*h_{-3} + w[1]*h_{-2} + w[2]*h_{-1} + w[3]*x`) rather than `F.conv1d`, ensuring `T > 1` prefill and `T = 1` decode execute the exact same arithmetic order.
- **`bigram-hash` state packing (`D_packed = 899`):** Concatenates `[x_smear (896), has_prev (1), last_tok // 256 (1), last_tok % 256 (1)]`. Because `bfloat16` represents every integer in `[0, 256]` exactly with zero rounding error, `(b1, b0)` reconstructs `prev_token` bit-exactly for any `vocab_size <= 65,536`.
- **Verification (`runs/arch-lit/prove_exactness.py`):** Compares `MeteredLM.generate_many` (ragged batched `Engine.generate_multi`, greedy `temperature=0.0`, 14 prompts spanning lengths `[2..108]` across all four validation subsets plus calculator/short probes, `max_tokens=24`) and `Engine.generate_batch` (`num_samples=2`) against a step-by-step no-cache full-sequence forward (`model(full_ids)[:, -1, :]`).

| Arm | CPU (`fp32`) batched / single | CPU max prefill logit Δ | CUDA (`fp32` / `bf16`) check |
|---|---|---|---|
| `w2` | 14/14 / 14/14 | 0.0 | Untrained `bf16` single 14/14, batched 13/14 (cuBLAS `bf16` batch-shape tie) |
| `gated-attn` | 14/14 / 14/14 | 0.0 | Strict deterministic GPU `torch.compile` + step OK |
| `canon` | 14/14 / 14/14 | 0.0 | CUDA `fp32`: **14/14 / 14/14** (diff `0.0`); `bf16` single 14/14, batched 13/14; strict GPU compile+step OK |
| `bigram-hash` | 14/14 / 14/14 | 0.0 | CUDA `bf16`: **14/14 / 14/14** (diff `0.0`); strict GPU compile+step OK |

Every trained pilot and full checkpoint additionally runs `NANOCHAT_DTYPE=float32 prove_exactness.py` (strictly requiring 14/14 token-for-token agreement on CUDA) and diagnostic `bfloat16 prove_exactness.py` on the live checkpoint.

## FLOP accounting, parameters, and `check_flops`

All arms retain `n_layer=14`, `n_embd=896`, `n_head=n_kv_head=7`, `sequence_len=1024`, `window_pattern='L'`, global batch `512 × 1,024 = 524,288` pretraining positions/update, and `98,304` SFT positions/update. `canon` includes `6 * conv_params` (`2,709,504` FLOPs/position, `+0.24%`) in `estimate_flops()` and `2 * conv_params` in prefill/decode; `bigram-hash` counts all `146,800,640` lookup parameters in `num_scaling_params()` with `0` matmul FLOPs in `estimate_flops()`.

| Arm | Total params | Extra params | Matmul params | FLOPs/pos | `check_flops` d4 (train/prefill/decode) | `check_flops` d14 (train/prefill/decode) |
|---|---:|---:|---:|---:|---|---|
| `w2` | 399,114,882 | 0 | 164,233,828 | 1,139,543,640 | 0.00% / −2.17% / 0.00% | 0.00% / −0.95% / 0.00% |
| `gated-attn` | 410,354,306 | +11,239,424 (`c_gate`) | 175,473,252 | 1,206,980,184 | 0.00% / −2.12% / 0.00% | 0.00% / −0.89% / 0.00% |
| `canon` | 399,566,466 | +451,584 (`CanonLayer`) | 164,233,828 | 1,142,253,144 | +0.31% / −1.86% / +0.31% | +0.27% / −0.68% / +0.27% |
| `bigram-hash` | 545,915,522 | +146,800,640 (`bigram_wte`) | 164,233,828 | 1,139,543,640 | 0.00% / −2.17% / 0.00% | 0.00% / −0.95% / 0.00% |

| Arm | Pilot steps | Pilot FLOPs | Full steps | Full pretrain FLOPs | Total FLOPs at tail 25 | Total FLOPs at tail 75 | Total FLOPs at tail 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w2` | 1,184 | 7.0738e+17 | 4,737 | 2,830,116,177,932,451,840 | 2,991,539,444,731,084,800 | 2,997,140,529,630,412,800 | 2,999,941,072,080,076,800 |
| `gated-attn` | 1,118 | 7.0748e+17 | 4,456 | 2,819,780,090,215,268,352 | 2,990,756,152,406,704,128 | 2,996,688,701,407,100,928 | 2,999,654,975,907,299,328 |
| `canon` | 1,181 | 7.0727e+17 | 4,725 | 2,829,658,937,307,955,200 | 2,991,466,021,778,620,416 | 2,997,080,424,432,009,216 | 2,999,887,625,758,703,616 |
| `bigram-hash` | 1,184 | 7.0738e+17 | 4,737 | 2,830,116,177,932,451,840 | 2,991,539,444,731,084,800 | 2,997,140,529,630,412,800 | 2,999,941,072,080,076,800 |

All lineages satisfy `<= 3e18` FLOPs at tail 25, tail 75, and even tail 100. CPU smoke tests (`runs/arch-lit/smoke_test.py`) verified optimizer creation (`setup_optimizer()`), backward pass, and `scripts/evaluate.py` scoring (`638/638`) on every arm.

## Study design and pre-registered gate

- **Stage A (pilot):** 25% of W2 updates (`1,184` W2/bigram-hash, `1,181` canon, `1,118` gated-attn) with `warmup_steps=40` and `warmdown_ratio=0.25` on W2's 4×L40S layout (`20/40/40` FineWeb/FineMath/CodeParrot). Evaluated with W39's `bpb.py` (`10,485,760` held-out positions per source, identical token digests), `w5-capture.py` (`638/638`), and GPU `prove_exactness.py`.
- **Pre-registered gate:** A candidate passes iff `(w2_FineMath_BPB - arm_FineMath_BPB) + (w2_CodeParrot_BPB - arm_CodeParrot_BPB) >= 0.005` AND `arm_FineWeb_BPB - w2_FineWeb_BPB <= 0.005`.
- **Stage B (auto-submitted):** `w47-gate` (`5252117`) evaluated the Stage A gate, wrote `gate.json` (`passing_arms: ["canon", "bigram-hash"]`), and submitted full pretraining + W34 stacked SFT (`256 × 24 × 384`, 1,416 updates, LR frac `0.8`, `gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1`) + tail (`192 × 32 × 512`, 150-update horizon, `stop-after 75`, LR frac `0.4`, `gsm8k:16,mbpp:8,tinygsm:0.125`) in strict deterministic SFT (`W47_STRICT=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, math SDP, seeds `1, 2, 42`), evaluated at tail `25` (primary) and `75`.
- **SFT retry & extension gate:** Initial SFT arrays `5259718`, `5259722`, `5259726` failed immediately (`exit 2:0`) with `torchrun: error: ambiguous option: --run could match --run-path, --run_path` because `--` was omitted before `"$runner/launch.py"`. Fixed `sft.sh` to pass `-- "$runner/launch.py"` and `--run=dummy`, added an automatic `+1.0 pp` tail-25 extension gate (`w47-sft-gate` `5264023`) to extend passing candidates and `w2` to seeds `3, 4, 5`, and resubmitted SFT arrays `5264017`, `5264019`, `5264021` reusing the completed Stage B bases.

## Stage A & Stage B results

### Stage A pilot BPB, exactness, and gate

| Architecture | Updates | FLOPs | FineWeb BPB | FineMath BPB | CodeParrot BPB | Combined FM+CP gain | FineWeb Δ | Gate | Median pos/s | Exactness (GPU `fp32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `w2` | 1,184 | 7.073797e+17 | 1.113681 | 0.770170 | 0.540951 | — | — | Control | 368,658 | 14/14 exact |
| `gated-attn` | 1,118 | 7.074762e+17 | 1.111516 | 0.772222 | 0.542321 | -0.003423 | -0.002165 | FAIL | 347,582 | 14/14 exact |
| `canon` | 1,181 | 7.072650e+17 | 1.105588 | 0.767285 | 0.537326 | +0.006510 | -0.008092 | PASS | 263,050 | 14/14 exact |
| `bigram-hash` | 1,184 | 7.073797e+17 | 1.111724 | 0.766187 | 0.531485 | +0.013449 | -0.001957 | PASS | 356,970 | 14/14 exact |

### Stage B full-screen BPB and exactness

| Architecture | Updates | FineWeb BPB | FineMath BPB | CodeParrot BPB | Exactness (GPU `fp32`) |
|---|---:|---:|---:|---:|---|
| `w2` | 4,737 | 1.029506 | 0.681889 | 0.443584 | 14/14 exact |
| `canon` | 4,725 | 1.022864 | 0.680037 | 0.440722 | 14/14 exact |
| `bigram-hash` | 4,737 | 1.027368 | 0.678191 | 0.433115 | 14/14 exact |

### Stage B official validation & SFT extension gate

Pending completion of SFT retry arrays `5264017`, `5264019`, `5264021` (seeds `1, 2, 42`, tails `25` and `75`) and `+1.0 pp` extension gate `5264023` (seeds `3, 4, 5`).

## Kuma provenance & collection

- **Scratch root:** `/scratch/bche/cs433-arch-lit-w47`
- **Pinned repo:** `/scratch/bche/cs433-marin-integration-9796ab9/repo` (`9796ab994331a7eabc27792091aedb5c76e2dd2d`)
- **Slurm jobs:**
  - `5252115_[0-3]` (`w47-pilot`, `COMPLETED`, `0:0`)
  - `5252117` (`w47-gate`, `COMPLETED`, `0:0`)
  - `5259716` (`w47-full-w2`, `COMPLETED`, `0:0`, `01:57:03`)
  - `5259720` (`w47-full-canon`, `COMPLETED`, `0:0`, `02:45:42`)
  - `5259724` (`w47-full-bigram-hash`, `COMPLETED`, `0:0`, `02:00:30`)
  - `5259718_[0-2]`, `5259722_[0-2]`, `5259726_[0-2]` (initial SFT arrays, `FAILED`, `2:0`, `torchrun --run` bug)
  - `5264017_[0-2%3]` (`w47-sft-w2` retry, seeds `1, 2, 42`, `PD (Priority)`)
  - `5264019_[0-2%3]` (`w47-sft-canon` retry, seeds `1, 2, 42`, `PD (Priority)`)
  - `5264021_[0-2%3]` (`w47-sft-bigram-hash` retry, seeds `1, 2, 42`, `PD (Priority)`)
  - `5264023` (`w47-sft-gate`, `mig12gb`, `--dependency=afterok:5264017:5264019:5264021`, checks `+1.0 pp` tail-25 gate and submits `w47-sft-ext-<arm>` for seeds `3, 4, 5`)

Collect status, gate decisions, and rendered tables with:

```bash
ssh kuma 'bash /scratch/bche/cs433-arch-lit-w47/runner/collect.sh'
```

## Packaging note (`make_submission`)

Because shared `nanochat/gpt.py` is left unmodified during research, a final submission for a winning variant `<winner>` materializes the model variant directly into `nanochat/gpt.py` before packaging:

```bash
python runs/arch-lit/model_variant.py <winner> nanochat/gpt.py > nanochat/gpt.w47.py
mv nanochat/gpt.w47.py nanochat/gpt.py
python -m scripts.check_flops --depth 4 --max-seq-len 256
python -m scripts.make_submission --model "sft:stacked-tail-s<seed>:25" --runner runs/experiment.sh --out submission/
python -m scripts.evaluate --submission submission/
```

Every checkpoint serializes `model_config["architecture"] = "<winner>"` (and the same `CanonLayer` / `c_gate` / `bigram_wte` module hierarchy). `scripts/make_submission.py` copies `model_000025.pt`, `meta_000025.json`, the tokenizer, and the data manifests unchanged, and the grader's unmodified `scripts/evaluate.py`, `nanochat/engine.py`, `nanochat/inference.py`, and `solvers/default.py` instantiate and evaluate the checkpoint directly through `nanochat/gpt.py`.
