#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$root/preflight.ok"
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv

evaluate() {
    local tag=$1 step=$2
    local stem=$root/results/$tag
    "$python" -m scripts.evaluate --model "sft:$tag:$step" --output "$stem.json.tmp" \
        --save-outputs "$stem.predictions.jsonl.tmp"
    mv "$stem.predictions.jsonl.tmp" "$stem.predictions.jsonl"
    mv "$stem.json.tmp" "$stem.json"
}

soup() {
    "$python" "$runner/soup.py" "$root" build "$1"
    evaluate "$1" 0
}

exec 9>"$root/logs/$1-${SLURM_ARRAY_TASK_ID:-0}.lock"
flock -n 9
seeds=(1 2 42 3 4 5)
case $1 in
    saved)
        seed=${seeds[SLURM_ARRAY_TASK_ID]}
        for recipe in parent25 snapshots2 snapshots4; do
            soup "$recipe-s$seed"
        done
        ;;
    strict)
        seed=${seeds[SLURM_ARRAY_TASK_ID]}
        parent=parent-s$seed
        source_parent=$("$python" "$runner/soup.py" "$root" parent "$seed")
        link=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent
        [[ -L $link ]] || ln -sT "$source_parent" "$link"
        test "$(readlink "$link")" = "$source_parent"
        export CUBLAS_WORKSPACE_CONFIG=:4096:8
        for offset in 0 1 2 3; do
            order_seed=$seed
            if ((offset > 0)); then order_seed=$((1000 * offset + seed)); fi
            tag=strict-s$seed-$offset
            export W27_RECEIPT_DIR=$root/results/$tag.environment
            mkdir -p "$W27_RECEIPT_DIR"
            "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$w27/runner/adapter.py" \
                deterministic "$w34/shared/trainer.py" -- "$root/order-trainer.py" \
                --seed "$order_seed" --load-optimizer 0 --val-every -1 --run dummy \
                --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tag" \
                --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
                --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 25 --save-every 25 \
                --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
        done
        unset CUBLAS_WORKSPACE_CONFIG
        evaluate "strict-s$seed-0" 25
        for tails in 2 3 4; do
            soup "tails$tails-s$seed"
        done
        ;;
    cross) # SCOUTING ONLY, not submittable
        soup cross
        ;;
    *) exit 2 ;;
esac
