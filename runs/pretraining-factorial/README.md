# CS-433 pretraining substitution experiment

The two new arms are 60/40/0 and 60/0/40 in FineWeb / FineMath / CodeParrot order. They complete a two-by-two substitution design with the archived 100/0/0 and 20/40/40 arms. Either intervention replaces 40 percentage points of FineWeb. The data builds, tokenizer, d12 initialization seed 42, step count, learning-rate schedule, device batch, global batch, and GPU geometry follow the first pretraining screen.

Each new run performs 2,457 d12 steps under four L40S ranks, device batch 32, and global batch 512 × 1,024. Each final base feeds the frozen 147-step SFT diagnostic with the same task blend and optimizer warm-start. The official evaluator scores all 638 validation problems at both checkpoints. The final base also runs the common FineWeb BPB replay. Training-mixture BPB describes each arm's own held-out source blend.

## Kuma reproduction

Stage this directory in `/scratch/bche/cs433-pretraining-factorial-a5c7c4a/runner/`. `stage.sh` checks the first screen's evidence hashes and validates the cached corpus fingerprints. It derives `setup.sh` and `run.sh` from the verified first-screen runners and links the archived controls for analysis. To reproduce independently, use fresh output roots in the staging script and commands below.

```bash
root=/scratch/bche/cs433-pretraining-factorial-a5c7c4a
cd "$root/runner"
bash stage.sh
sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:4 -c 32 \
  -t 01:45:00 --array=0-1 --job-name=cs433-pretrain-2x2 \
  -o "$root/logs/slurm-%A_%a.log" --wrap="bash $root/runner/run.sh" | tee train-job-id
```

When both tasks finish, `bash collect.sh` verifies artifact hashes, source fingerprints, Slurm receipts, and all four base optimizer shards per new model. The script rechecks the official evaluations and creates `comparison.json`, `RESULTS.md`, and the compact evidence archive. The work index is `/work/cs-433/team_test/bche/pretraining-factorial-a5c7c4a/`. Scratch stores the outputs and weights.

For each data source, `analyze.py` estimates its replacement effect at both settings of the other source. The interaction is the difference between these conditional effects. Each estimate uses paired item correctness and the official equal subset weights. Percentile intervals use 20,000 paired resamples stratified by subset. These intervals represent item uncertainty on this public validation suite. The design has one trained checkpoint per condition at the same seed, so the variability across training seeds remains unmeasured.

Both new base model files, checkpoint metadata, and rank-specific optimizer shards remain under `<arm>/base_checkpoints/d12/`. The accompanying tokenizer comes from the verified baseline cache and is linked at `<arm>/tokenizer/`.
