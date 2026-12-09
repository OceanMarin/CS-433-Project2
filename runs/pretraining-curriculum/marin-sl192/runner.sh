#!/bin/bash
# =============================================================================
# CS-433 P2 — one SFT run + eval + error-analysis, over a FROZEN base, on Kuma.
#   sbatch sft_run.sh                                          # A0.1 baseline reproduce
#   sbatch sft_run.sh gsm8k_x16 "gsm8k:16,mbpp:8,tinygsm:1,smoltalk:1"   # an A1 ablation
# Each job is self-contained: trains -> evaluates -> prints analyze.py table in its log.
# Output: chatsft_checkpoints/<EXP>/ , results/<EXP>.json , results/<EXP>_outputs.jsonl
# =============================================================================
#SBATCH --job-name=sft
#SBATCH --account=cs-433         # course account — confirmed on Kuma with the 'academic' qos
#SBATCH --partition=l40s         # academic qos likely blocked on h100; use l40s or mig (confirm with the srun test in chat)
#SBATCH --qos=academic           # cs-433's Kuma qos (MaxWall 1 day)
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/mollagno/nanochat/logs/sft_%j.out
#SBATCH --error=/scratch/mollagno/nanochat/logs/sft_%j.err
# NOTE: #SBATCH can't expand variables, so these two paths are hardcoded.
# Run once before submitting:  mkdir -p /scratch/mollagno/nanochat/logs

set -euo pipefail
export NANOCHAT_BASE_DIR=/scratch/bche/cs433-marin-integration-9796ab9/curriculum-front/nanochat   # your built data + matching tokenizer
OUT=$NANOCHAT_BASE_DIR/results                        # eval json + outputs -> scratch
source .venv/bin/activate
mkdir -p "$OUT" "$NANOCHAT_BASE_DIR/logs"

# --- FROZEN BASE (pre-SFT) — wired up once in Step 1 (see chat) --------------
BASE_TAG=curriculum-front        # -> $NANOCHAT_BASE_DIR/base_checkpoints/bche_pre2394/model_002394.pt
BASE_STEP=2457
NGPU=1

# --- FIXED SFT COMPUTE (equal across ALL runs so only the mixture varies) -----
# 147 steps x 512 x 1024 tokens on this base ~= 5.65% SFT share (within the 8.1% headroom).
# Override for the Plan C budget sweep:  NITERS=210 sbatch sft_run.slurm ...
NITERS=${NITERS:-147}
# Plan B hyperparameters: pass extra chat_sft flags via EXTRA, e.g.
#   EXTRA="--init-lr-frac 0.4" sbatch sft_run.slurm lr04 "<recipe>"
EXTRA=${EXTRA:-}

# --- this experiment ---------------------------------------------------------
EXP=${1:-baseline_repro}
MIX=${2:-"gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"}

echo "=== $EXP | base $BASE_TAG:$BASE_STEP | iters=$NITERS | mix=$MIX | $(date) ==="

# Train. --load-optimizer 0 is REQUIRED here: bche's base ships model+meta+tokenizer only,
# no optim_ shards. It also makes the run independent of the pretraining GPU count.
torchrun --standalone --nproc_per_node=$NGPU -m scripts.chat_sft -- \
  --source base --model-tag "$BASE_TAG" --model-step $BASE_STEP \
  --output-tag "$EXP" --mixture "$MIX" \
  --num-iterations $NITERS --load-optimizer 0 \
  --save-every 25 --run dummy $EXTRA

# Evaluate on the full 638-problem suite, saving per-problem outputs (to scratch).
python -m scripts.evaluate --model "sft:$EXP" \
  --output "$OUT/${EXP}.json" --save-outputs "$OUT/${EXP}_outputs.jsonl"

# Error analysis (A0.2) — self-reports in this job's log.
echo "--- analyze.py $EXP ---"
python analyze.py "$OUT/${EXP}_outputs.jsonl"

echo "=== DONE $EXP | $(date) ==="