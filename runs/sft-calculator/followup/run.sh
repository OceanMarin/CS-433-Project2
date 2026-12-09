#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phase=$1
seeds=(1 2 42)
seed=${seeds[SLURM_ARRAY_TASK_ID % 3]}
if [[ $phase == screen ]]; then
    arms=(tiny08 tiny17 lower-lr)
    arm=${arms[SLURM_ARRAY_TASK_ID / 3]}
    cap=150
    steps=(100 125 150)
else
    arm=$(cat "$root/sweep-arm")
    cap=200
    steps=(25 50 75 100 125 150 175 200)
fi
mixture=gsm8k:16,mbpp:8
lr=0.8
case "$arm" in
    tiny08) mixture+=,tinygsm:0.08 ;;
    tiny17) mixture+=,tinygsm:0.17 ;;
    lower-lr) lr=0.4 ;;
    *) exit 2 ;;
esac
tag=$phase-$arm-s$seed

evaluate() {
    "$python" "$runner/capture.py" --model "$1" --output "$root/results/$2.json" \
        --save-outputs "$root/results/$2.predictions.jsonl" --diagnostics "$root/results/$2.calls.json"
}

test -s "$root/preflight.json"
nvidia-smi --query-gpu=name,driver_version --format=csv
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag"
"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$original/runner/trainer.py" \
    --seed "$seed" --source sft --model-tag "seed-$seed" --model-step 871 \
    --output-tag "$tag" --mixture "$mixture" --num-iterations "$cap" --load-optimizer 0 \
    --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --init-lr-frac "$lr" \
    --save-every 25 --val-every -1 --run dummy
for step in "${steps[@]}"; do
    evaluate "sft:$tag:$step" "$tag-$step"
done
if [[ $phase == screen && $arm == lower-lr ]]; then
    for control in calculator-tail regular-tail; do
        for step in 100 150; do
            evaluate "sft:$control-s$seed:$step" "$control-s$seed-$step"
        done
    done
fi
