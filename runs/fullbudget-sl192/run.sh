#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/budget-preflight.json"

case "${SLURM_ARRAY_TASK_ID:-}" in
    0) arm=pre6977_sft417; step=6977 ;;
    1) arm=pre6857_sft537; step=6857 ;;
    *) echo 'Expected array task 0 or 1' >&2; exit 2 ;;
esac

# Keep Marin's recipe body and change only its scratch destination and parent checkpoint.
sed -e "s|^export NANOCHAT_BASE_DIR=/scratch/mollagno/nanochat|export NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR|" \
    -e "s/^BASE_TAG=bche_pre2394/BASE_TAG=$arm/" \
    -e "s/^BASE_STEP=2394$/BASE_STEP=$step/" sft_run.slurm > "$root/$arm.slurm"
nvidia-smi --query-gpu=name,driver_version --format=csv
bash "$root/$arm.slurm" "$arm" "$mixture" | tee "$root/$arm.transcript.txt"
"$venv/bin/python" analyze.py "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl" > "$root/$arm.analysis.txt"
"$venv/bin/python" "$runner/verify.py" result "$root" "$marin" "$arm"
