# W27 deterministic training calibration

**SFT verdict — go for paired comparisons.** Strict SFT produced byte-identical seed-1 parents after 1,416 updates and ran at **84,730 vs 98,526 positions/s**, a **14.0% throughput reduction**. At the primary tail-75 endpoint, strict SFT scored **36.55%** against **36.36%** for the average of the W28 and W28b fresh default-mode controls on the same W2 base. The paired difference was **+0.19 pp**, with item 95% interval **[−1.66, +2.08]** and seed 95% interval **[−2.59, +2.98]**. This calibration supports using strict SFT in both arms when exact repeatability matters. Pretraining is reserved for the separate collection of `5240027`.

## SFT reproducibility and throughput

Parent job `5240028` ran the default timing control and both full deterministic seed-1 parents on the same L40S (`kl018`). Both saved `model_001416.pt` files and both `loss.tsv` files passed direct byte comparison. The loss files contain 1,416 canonical update and six-decimal EMA loss rows with timing fields omitted. The model SHA-256 was `d92842713b283b134d63a03913ba22cf132c0b84754ec3acd060b5f3fb928180` for both parents. The loss SHA-256 was `eeea5038039edd6728fd706080674ed8c50d1c15fd5c3fe1d4db31f2ca8bdfd4`.

| SFT run | Updates | Positions/s at updates 11–100 | Positions/s over all updates after 10 |
|---|---:|---:|---:|
| Default timing control | 100 | 98,526 | 98,526 |
| Deterministic parent A | 1,416 | 84,868 | 84,346 |
| Deterministic parent B | 1,416 | 84,592 | 84,514 |
| Deterministic mean | 1,416 | **84,730** | **84,430** |

The matched timing window implies **16.3% more time per update** in strict mode. The default control covers the same LR schedule through update 100. Both modes recorded **1,139,543,640 FLOPs per position**. Every strict tail ledger matched the corresponding fresh and archived default W2 ledgers. Tail update 100 recorded **2.999941072080077e18 FLOPs** in each lineage, below the 3e18 cap.

## Tail validation on the frozen W2 base

The parity reference is a fresh default-mode parent and tail for each seed under the same recipe. W28 (`5237043`) and W28b (`5238352`) each trained their own control parents from the frozen W2 base. The archived W2 score of **39.55%** and W20's **40.18%** tail-only rerun both use the historical parent weights. They measure performance conditional on those parents. The two fresh default controls averaged **36.79%** and **35.93%** at tail 75. [W28](../sft-parent-d14/RESULTS.md) · [W28b](../sft-parent-d14b/RESULTS.md) · [W20](../sft-tail-interventions/RESULTS.md)

The analysis verified the fresh controls' base ancestry, parent and tail schedules, data fingerprints, FLOPs ledgers, evaluation config, and all 638 per-item records at each step. The joint comparison subtracts the mean W28 and W28b correctness for each seed and item from W27 correctness. It keeps the three seeds as the units for the paired t interval. The paired item interval uses 20,000 stratified resamples of validation IDs within the four equally weighted subsets, preserving the same sampled IDs across all three runs and seeds. These intervals describe the tested seeds and observed controls.

| Tail update | Seed | Deterministic | W28 control | W28b control | Δ vs fresh average (pp) |
|---:|---:|---:|---:|---:|---:|
| 50 | 1 | 29.91% | 32.62% | 31.18% | −1.99 |
| 50 | 2 | 41.56% | 38.77% | 37.64% | +3.36 |
| 50 | 42 | 39.75% | 41.18% | 38.15% | +0.09 |
| 75 | 1 | 33.70% | 31.96% | 32.88% | +1.28 |
| 75 | 2 | 37.98% | 39.83% | 38.06% | −0.96 |
| 75 | 42 | 37.98% | 38.59% | 36.84% | +0.26 |
| 100 | 1 | 36.07% | 31.70% | 31.55% | +4.45 |
| 100 | 2 | 39.07% | 40.02% | 40.78% | −1.34 |
| 100 | 42 | 38.78% | 36.32% | 38.11% | +1.57 |

| Tail update | Deterministic mean | Fresh control mean | Difference (pp) | Paired item 95% (pp) | Paired seed 95% (pp) |
|---:|---:|---:|---:|---:|---:|
| 50 | 37.07% | 36.59% | +0.48 | [−1.43, +2.39] | [−6.22, +7.18] |
| 75 | 36.55% | 36.36% | +0.19 | [−1.66, +2.08] | [−2.59, +2.98] |
| 100 | 37.97% | 36.41% | +1.56 | [−0.26, +3.40] | [−5.62, +8.75] |

At tail 75, the separate contrast with W28 was **−0.24 pp**, item interval **[−2.30, +1.83]**, seed interval **[−4.76, +4.29]**. The separate contrast with W28b was **+0.63 pp**, item interval **[−1.55, +2.84]**, seed interval **[−0.94, +2.19]**. All intervals span zero. The validation-selected recipe peaks among the measured checkpoints were **37.97% at update 100** for strict SFT and **36.59% at update 50** for the averaged fresh controls.

## Initial submission and correction

| Job | Planned comparison | Final state | Exit code | Elapsed | Node |
|---|---|---|---|---|---|
| `5237036` | Two deterministic d14 prefixes and one default control, 100 updates each on four L40S ranks | FAILED | `1:0` | `00:00:00` | `kl007` |
| `5237037` | Two deterministic seed-1 SFT parents of 1,416 updates and a 100-update default timing control | FAILED | `1:0` | `00:00:00` | `kl007` |
| `5237038_[0-2%2]` | SFT tails for seeds 1, 2 and 42, gated on exact parent equality | CANCELLED | `0:0` | `00:00:00` | Unassigned |

The two logs in `/scratch/bche/cs433-deterministic-training-c4547f63/logs/` report `setup.sh: No such file or directory` on line 3. The submission passed `run.sh` directly to `sbatch`. Slurm copied it to `/var/spool/slurmd/job<id>/slurm_script`, so `dirname "$0"` resolved to the spool directory. The dependent job was cancelled when `afterok:5237037` became impossible. The scratch `results/` directory is empty.

The repository's [submission script](submit.sh) now uses `sbatch --wrap` to execute `bash` on the deployed absolute `run.sh` path. A local smoke check executed all three generated commands from a separate spool directory and verified that the tail used the parent job ID in its dependency. The archived Kuma runner and failure logs are preserved. This collection launched no replacement GPU jobs.

## Exact configuration for a repeat

Use deterministic mode for both arms of subsequent paired SFT comparisons, with the same GPU model, driver, rank order, data, batch sizes and software stack. Set `CUBLAS_WORKSPACE_CONFIG` before importing PyTorch. The W27 default timing control used the same launch environment with the cuBLAS workspace setting unset and stock backend selection.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

The [adapter](adapter.py) applies the strict settings on each rank and writes a rank receipt. Leave `torch.compile` enabled in both arms. Run the official evaluator in its own process with its published configuration.

```python
torch.use_deterministic_algorithms(True, warn_only=False)
flash_attention.USE_FA3 = False
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
```

The four-rank pretraining probe retains W2's 4,737-step schedule and saves at update 100 via `--base-stop-after 100`. It uses seed 42, full context 1,024, 32 sequences per rank per microbatch, and 512 sequences per update. Omit the adapter stop flag for full runs. The parent retains the 2,220-update schedule with the original stop at 1,416 and initial LR fraction 0.8. The tail retains the 150-update schedule with the original stop at 100 and initial LR fraction 0.4. Both SFT stages use context 192, 32 sequences per microbatch, 512 per update, a fresh optimizer, and the published mixtures. Compare model SHA-256 and canonical six-decimal loss rows. Measure throughput over updates 11–100 on the same allocation for each stage. The gate releases the score calibration only after the two seed-1 parents match. A fresh run should use a new scratch root and the corrected launcher.

The archived `preflight.json` records PyTorch `2.9.1+cu128`, CUDA `12.8`, Triton `3.5.1`, cuBLAS `12.8.4.1`, cuDNN `9.10.2.21`, NCCL `2.27.5` and kernels `0.17.2`, along with the W2 data and tokenizer fingerprints. To inspect the archived job receipts and probe for any rendered results, run:

```bash
ssh kuma 'bash /scratch/bche/cs433-deterministic-training-c4547f63/runner/collect.sh'
```

## Resubmission

Kuma accepted the corrected launcher on 2026-12-08 under `/scratch/bche/cs433-deterministic-training-621a6aed`. Parent job `5240028` completed in `01:05:15` with exit code `0:0`. The equality gate released tail array `5240029`. The seed-1, seed-2 and seed-42 tasks completed in `00:05:46`, `00:36:56` and `00:37:23`, respectively, each with exit code `0:0`. Parent and tail receipts, official prediction files and metadata are under the scratch root. The collector below renders the original historical comparison. The revised SFT parity analysis pairs those strict predictions with `results/control-s<seed>-<step>.predictions.jsonl` in `/scratch/bche/cs433-sft-parent-d14-w28` and `/scratch/bche/cs433-sft-parent-d14b-w28b`. Pretraining probe `5240027` is outside this SFT adjudication.

```bash
ssh kuma 'bash /scratch/bche/cs433-deterministic-training-621a6aed/runner/collect.sh'
```
