#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export HF_HUB_OFFLINE=1

evaluate() {
    "$python" -m scripts.evaluate --model "$1" --output "$root/results/$2.json" \
        --save-outputs "$root/results/$2.predictions.jsonl"
}

nvidia-smi --query-gpu=name,driver_version --format=csv
task=$SLURM_ARRAY_TASK_ID
if (( task >= 9 )); then
    seeds=(1 2 42)
    seed=${seeds[task - 9]}
    evaluate "sft:seed-$seed:650" "control-s$seed-mid"
    exit 0
fi

IFS=$'\t' read -r arm seed mixture < <(sed -n "$((task + 2))p" "$runner/arms.tsv")
tag=$arm-s$seed
checkpoint=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
test ! -e "$checkpoint"
printf 'Arm %s, seed %s, mixture %s\n' "$arm" "$seed" "$mixture"
"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/seeded_sft.py" --seed "$seed" \
    --source base --model-tag "$base_tag" --model-step 6977 --output-tag "$tag" \
    --mixture "$mixture" --load-optimizer 0 --num-iterations 1120 \
    --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --val-every 0 --save-every 100 --run dummy

final=$(find "$checkpoint" -maxdepth 1 -name 'meta_*.json' -printf '%f\n' | sort | tail -n 1)
number=${final#meta_}
step=$((10#${number%.json}))
mid=$(( ((3 * step + 200) / 400) * 100 ))
evaluate "sft:$tag:$step" "$tag-final"
evaluate "sft:$tag:$mid" "$tag-mid"
