#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arms=(gsm16 fit192 calculator-tail regular-tail)
seeds=(1 2 42)
index=$SLURM_ARRAY_TASK_ID
arm=${arms[index / 3]}
seed=${seeds[index % 3]}
tag=$arm-s$seed
parent=base
parent_tag=pre6977_sft417
parent_step=6977
mixture=$normal
cap=1120
extra=()
case "$arm" in
    gsm16) mixture=gsm8k:16,mbpp:8,tinygsm:1,metamathqa:0.5; mid=800 ;;
    fit192) extra+=(--gsm8k-fit192); mid=650 ;;
    calculator-tail|regular-tail)
        parent=sft
        parent_tag=seed-$seed
        parent_step=871
        cap=150
        mid=100
        if [[ $arm == calculator-tail ]]; then
            mixture=gsm8k:16,mbpp:8
        fi
        ;;
esac
test -s "$root/preflight.json"
out=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
test ! -e "$out"
nvidia-smi --query-gpu=name,driver_version --format=csv
"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$runner/trainer.py" \
    --seed "$seed" "${extra[@]}" --source "$parent" --model-tag "$parent_tag" --model-step "$parent_step" \
    --output-tag "$tag" --mixture "$mixture" --num-iterations "$cap" --load-optimizer 0 \
    --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
    --save-every "$mid" --val-every -1 --run dummy

evaluate() {
    "$python" "$runner/capture.py" --model "$1" --output "$root/results/$2.json" \
        --save-outputs "$root/results/$2.predictions.jsonl" --diagnostics "$root/results/$2.calls.json"
}

last=$(find "$out" -maxdepth 1 -name 'meta_*.json' -printf '%f\n' | sort | tail -n1)
last=${last#meta_}
step=$((10#${last%.json}))
test "$step" -gt "$mid"
evaluate "sft:$tag:$step" "$tag-final"
evaluate "sft:$tag:$mid" "$tag-mid"
if [[ $arm == regular-tail ]]; then
    evaluate "sft:seed-$seed:871" "control-s$seed-final"
    evaluate "sft:seed-$seed:650" "control-s$seed-mid"
fi
