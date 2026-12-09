#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
line=$((SLURM_ARRAY_TASK_ID + 2))
IFS=$'\t' read -r arm context batch microbatch steps seed mixture < <(sed -n "${line}p" "$runner/arms.tsv")
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$arm"
nvidia-smi --query-gpu=name,driver_version --format=csv
printf 'Arm %s, mixture %s, seed %s, context %s, batch %s, microbatch %s, cap %s\n' \
    "$arm" "$mixture" "$seed" "$context" "$batch" "$microbatch" "$steps"
"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$runner/seeded_sft.py" --seed "$seed" \
    --source base --model-tag "$base_tag" --model-step 2457 --output-tag "$arm" \
    --mixture "$mixture" --load-optimizer 0 --num-iterations "$steps" \
    --max-seq-len "$context" --batch-size "$batch" --device-batch-size "$microbatch" \
    --val-every 0 --save-every 25 --run dummy

evaluate() {
    "$python" -m scripts.evaluate --model "$1" --output "$root/results/$2.json" \
        --save-outputs "$root/results/$2.predictions.jsonl"
}
final=$(find "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$arm" -maxdepth 1 -name 'meta_*.json' -printf '%f\n' | sort | tail -n 1)
final=${final#meta_}
step=$((10#${final%.json}))
intermediate=$(( ((3 * step + 50) / 100) * 25 ))
evaluate "sft:$arm:$step" "$arm"
evaluate "sft:$arm:$intermediate" "$arm-intermediate"
if [[ $seed == 123 ]]; then
    evaluate 'sft:cd25:650' 'control-intermediate'
fi
