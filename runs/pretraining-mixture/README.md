# CS-433 pretraining mixture screen

The two training runs use the same FineWeb, FineMath-4+, and CodeParrot-clean source builds, in pre-packing token proportions of 50/30/20 and 20/40/40. The source specifications follow the course example for FineMath and CodeParrot, with five and four catalog shards respectively. The course pipeline performs exact deduplication and validation decontamination. The FineWeb build, tokenizer, and four supervised training inputs come from the baseline cache.

The model is d12 with a full attention window and 1,024-token context. Each run uses four L40S ranks, device batch 32, global batch 512 sequences, 2,457 pretraining steps, and 147 fixed SFT steps. The inherited training seed is 42. SFT uses the historical `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` recipe with its optimizer warm-start and learning-rate schedule. The official solver grades all 638 public validation items at the base and SFT checkpoints using the same greedy configuration as the previous sweep. The existing FineWeb SFT result and predictions serve as the historical control. The control array task reuses its archived base weights for the direct official evaluation.

The separate FineWeb BPB measurement replays the historical final evaluation on the held-out FineWeb split with four ranks, batches of 32 by 1,024 positions per rank and 80 batches per rank. Training-mixture held-out BPB uses each model's respective validation mixture. The sampler's recorded source shares refer to rank-zero prefetched tokens before cropping and include the buffered tokens at checkpoint time. They describe the input stream and cannot measure each source's exact share of packed training positions.

## Kuma reproduction

Run from the staged `runner` directory with the existing caches and source checkout identified in `setup.sh`. The setup checks the source commit, fixed-SFT patch, previous runner, and tokenizer hash before use. The course fileset hit its storage limit, so `pretraining-mixture-a5c7c4a` under the work directory provides links to the experiment directories on scratch.

```bash
root=/scratch/bche/cs433-pretraining-mixture-a5c7c4a
work=/work/cs-433/team_test/bche/pretraining-mixture-a5c7c4a
cd "$root/runner"
prep=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 \
  -c 8 -t 01:45:00 -o "$work/logs/prep-%j.log" --wrap="bash $root/runner/prepare.sh")
sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:4 \
  -c 32 -t 01:45:00 --array=0-2 --dependency="afterok:$prep" \
  --kill-on-invalid-dep=yes -o "$work/logs/slurm-%A_%a.log" --wrap="bash $root/runner/run.sh"
```

Run `bash collect.sh` after all outputs are complete. It verifies the weights and evaluations, records Slurm receipts, and saves the comparison. The comparison uses paired 95% percentile intervals from 20,000 replicates stratified by the four official subsets. Each subset has equal weight in the official aggregate. These intervals describe uncertainty over validation items conditional on the trained weights. The screen uses one training seed per mixture and a historical FineWeb run.

`manifests/` and `fingerprints.json` record inputs. Each arm contains official evaluation JSON, predictions, checkpoint metadata, compute ledgers, BPB measurements, and checksums for the trained weights. Model and optimizer shards are under `base_checkpoints/d12` and `chatsft_checkpoints/d12` in that arm's scratch directory. The diagnostics can be retried by running `run.sh` with the arm name inside a matching four-GPU allocation after the previous attempt exits. The training markers cause completed stages to be reused in that directory.
