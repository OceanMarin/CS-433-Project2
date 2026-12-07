#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export HF_HUB_OFFLINE=1

ranking=$root/ranking
export NANOCHAT_BASE_DIR=$ranking/nanochat
case "${SLURM_ARRAY_TASK_ID:-}" in
    0)
        arm=fw60fm40-lr001
        case "$(cat "$ranking/lr001-policy")" in
            pin) EXTRA="$EXTRA --matrix-lr 0.02" ;;
            inherit) ;;
            *) echo 'Unknown matrix LR policy' >&2; exit 2 ;;
        esac
        ;;
    1) arm=fw60fm40-lr002 ;;
    2) arm=fineweb ;;
    *) echo 'Expected ranking task 0, 1 or 2' >&2; exit 2 ;;
esac
test -s "$ranking/preflight.json"
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$arm"
sed -e "s|^export NANOCHAT_BASE_DIR=/scratch/mollagno/nanochat|export NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR|" \
    -e "s/^BASE_TAG=bche_pre2394/BASE_TAG=$arm/" -e 's/^BASE_STEP=2394$/BASE_STEP=2457/' \
    sft_run.slurm > "$ranking/$arm.slurm"
nvidia-smi --query-gpu=name,driver_version --format=csv
bash "$ranking/$arm.slurm" "$arm" "$mixture" | tee "$ranking/$arm.transcript.txt"
"$venv/bin/python" "$root/rank_verify.py" result "$ranking" "$arm"
"$venv/bin/python" analyze.py "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl" > "$ranking/$arm.analysis.txt"
