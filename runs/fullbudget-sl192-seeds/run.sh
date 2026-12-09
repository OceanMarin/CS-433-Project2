#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

nvidia-smi --query-gpu=name,driver_version --format=csv
case "$SLURM_ARRAY_TASK_ID" in
    0|1)
        seed=$((SLURM_ARRAY_TASK_ID + 1))
        arm=seed-$seed
        export EXTRA="--max-seq-len 192 --seed $seed"
        # The private entry point adds only the SFT seed. Keep all recipe and evaluator arguments.
        sed -e "s|^export NANOCHAT_BASE_DIR=/scratch/mollagno/nanochat|export NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR|" \
            -e 's/^BASE_TAG=bche_pre2394/BASE_TAG=pre6977_sft417/' \
            -e 's/^BASE_STEP=2394$/BASE_STEP=6977/' \
            -e "s|-m scripts.chat_sft --|$root/seeded_sft.py --|" sft_run.slurm > "$root/$arm.slurm"
        bash "$root/$arm.slurm" "$arm" "$mixture" | tee "$root/$arm.transcript.txt"
        "$venv/bin/python" analyze.py "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl" > "$root/$arm.analysis.txt"
        ;;
    2)
        for step in 500 600 700 800 871; do
            arm=seed-42-step-$step
            "$venv/bin/python" -m scripts.evaluate --model "sft:seed-42:$step" \
                --output "$NANOCHAT_BASE_DIR/results/$arm.json" \
                --save-outputs "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl"
            "$venv/bin/python" analyze.py "$NANOCHAT_BASE_DIR/results/${arm}_outputs.jsonl" > "$root/$arm.analysis.txt"
        done
        ;;
    *) exit 2 ;;
esac
