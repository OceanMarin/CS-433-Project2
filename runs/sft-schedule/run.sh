#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

seeds=(1 2 42)
seed=${seeds[$((SLURM_ARRAY_TASK_ID % 3))]}
line=$((SLURM_ARRAY_TASK_ID / 3 + 2))
IFS=$'\t' read -r arm control iterations save_every init_lr warmdown mixture < <(sed -n "${line}p" "$runner/arms.tsv")
test -s "$root/preflight.json"
tag="$arm-s$seed"

evaluate() {
    local model=$1 step=$2
    "$python" -m scripts.evaluate --model "sft:$model:$step" \
        --output "$root/results/$tag-$step.json" --save-outputs "$root/results/$tag-$step.predictions.jsonl"
}

nvidia-smi --query-gpu=name,driver_version --format=csv
if [[ $arm == control ]]; then
    for step in 675 725 800 871; do
        evaluate "seed-$seed" "$step"
    done
else
    checkpoints="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag"
    test ! -e "$checkpoints"
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/seeded_sft.py" --seed "$seed" \
        --source base --model-tag "$base_tag" --model-step 6977 --output-tag "$tag" \
        --mixture "$mixture" --load-optimizer 0 --num-iterations "$iterations" \
        --max-seq-len 192 --batch-size 512 --device-batch-size 32 \
        --init-lr-frac "$init_lr" --warmdown-ratio "$warmdown" --final-lr-frac 0 \
        --val-every -1 --save-every "$save_every" --run dummy
    mapfile -t metadata < <(find "$checkpoints" -maxdepth 1 -name 'meta_*.json' -printf '%f\n' | sort)
    end=${metadata[-1]#meta_}
    final=$((10#${end%.json}))
    evaluate "$tag" "$final"
    for name in "${metadata[@]}"; do
        step_padded=${name#meta_}
        step=$((10#${step_padded%.json}))
        if ((step * 4 >= final * 3 && step < final)); then
            evaluate "$tag" "$step"
        fi
    done
fi
printf '%s\n' "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" > "$root/results/$tag.job"
