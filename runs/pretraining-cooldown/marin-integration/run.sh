#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/fingerprints.json"
export HF_HUB_OFFLINE=1

case "${SLURM_ARRAY_TASK_ID:-}" in
    0) arm=cd25; tag=bche_fm40_cp40_cd25_pre2457; step=2457 ;;
    1) arm=pre2394; tag=bche_pre2394; step=2394 ;;
    *) echo 'Expected array task 0 or 1' >&2; exit 2 ;;
esac

# Slurm directives are supplied at submission. The recipe body changes only paths and base identifiers.
sed -e "s|^export NANOCHAT_BASE_DIR=/scratch/mollagno/nanochat|export NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR|" \
    -e "s/^BASE_TAG=bche_pre2394/BASE_TAG=$tag/" \
    -e "s/^BASE_STEP=2394$/BASE_STEP=$step/" \
    sft_run.slurm > "$root/$arm.slurm"
nvidia-smi --query-gpu=name,driver_version --format=csv
bash "$root/$arm.slurm" "$arm" "$mixture" | tee "$root/$arm.transcript.txt"
"$venv/bin/python" "$root/verify.py" result "$root" "$arm"
"$venv/bin/python" analyze.py "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl" > "$root/$arm.analysis.txt"
