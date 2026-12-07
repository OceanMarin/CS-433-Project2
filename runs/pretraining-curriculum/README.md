# CS-433 FineMath order experiment

The two arms change when the model sees FineMath while preserving each rank's ordered FineWeb and FineMath packed-batch streams. Both consume 1,474 FineWeb updates and 983 FineMath updates, for 40.008% FineMath by packed target positions. Each update is source-pure and uses four microbatches per rank. The high-FineMath block contains 737 FineMath updates out of 1,228. The low-FineMath block contains 246 FineMath updates out of 1,229. The arms place those blocks first and last respectively, or last and first. The integer scheduler distributes FineMath updates evenly within each block.

`curriculum_train.py` wraps the existing pretraining entry point and replaces its training iterator. Each rank streams two separate native BOS-aligned best-fit packers. It hashes the packed input and target buffers as it consumes them and keeps the full rank/source exposure counts. Because the iterators are independent, swapping the block schedule leaves each source's within-stream order unchanged. The final unused lookahead in the trainer returns the current buffer without drawing another batch. No packed corpus is stored on disk. The pretraining LR, warmup, momentum and weight decay run continuously through the block boundary.

The d12 architecture, seed 42, 2,457 pretraining steps, four L40S ranks, per-rank batch 32, and global batch 512 × 1,024 are inherited from the first screen. The corpus manifests and tokenizer are verified against the archived 60/40 run. The final base feeds the unchanged 147-step optimizer-warm-start SFT diagnostic. The official solver evaluates all 638 public validation problems at both checkpoints. Common FineWeb BPB uses 80 batches per rank and records batch-level losses and packed-token identities for paired uncertainty.

## Kuma reproduction

Stage this directory under `/scratch/bche/cs433-pretraining-curriculum-a5c7c4a/runner/`. For an independent rerun, give `stage.sh` and the submission command fresh output paths.

```bash
root=/scratch/bche/cs433-pretraining-curriculum-a5c7c4a
cd "$root/runner"
bash stage.sh
sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:4 -c 32 \
  -t 01:45:00 --array=0-1 --job-name=cs433-curriculum \
  -o "$root/logs/slurm-%A_%a.log" --wrap="bash $root/runner/run.sh" | tee train-job-id
```

After both tasks finish, `bash collect.sh` rechecks the evaluation records, exposure counts and digests, final weights, and all four base optimizer shards per new arm. It compares the curricula with the archived 60/40 model and the 11.7051% cooldown model using paired item correctness on the common public validation set. The archived 60/40 run packs a continuously mixed document stream. The 11.7051% model also differs in its corpus and cooldown. Training-seed variability remains unmeasured.
