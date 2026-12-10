#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
slot=${SLURM_ARRAY_TASK_ID:?}
read -r tag base trunk branch horizon seed0 seed1 seed2 seed3 seed4 < <("$python" "$runner/trunk.py" "$root" parameters "$slot")
out=$root/runs/$tag
mkdir -p "$out"
exec 8>"$out/run.lock"
flock -n 8
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
for item in tokenizer data base_checkpoints; do
    if [[ ! -L $NANOCHAT_BASE_DIR/$item ]]; then ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"; fi
done
nvidia-smi --query-gpu=name,driver_version --format=csv

train() {
    local trainer=$1 wrapper=$2 label=$3 updates=$4 seed=$5
    shift 5
    if [[ -f $NANOCHAT_BASE_DIR/chatsft_checkpoints/$label/$(printf 'meta_%06d.json' "$updates") ]]; then return; fi
    export W27_RECEIPT_DIR=$out/$label
    mkdir -p "$W27_RECEIPT_DIR"
    CUBLAS_WORKSPACE_CONFIG=:4096:8 "$torchrun" --standalone --nproc_per_node=1 -- \
        "$w42/shared/adapter.py" deterministic "$trainer" -- "$wrapper" \
        --seed "$seed" --output-tag "$label" --stop-after "$updates" --run dummy --val-every -1 \
        --save-every -1 "$@" 2>&1 | tee "$out/$label.log"
}
parent=(--max-seq-len 512 --device-batch-size 12 --batch-size 192
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations "$horizon" --init-lr-frac 0.8)
train "$w42/shared/trainer.py" "$w42/shared/parent_rows.py" trunk "$trunk" "$seed0" \
    --source base --model-tag "$base" --model-step 4737 --load-optimizer 0 "${parent[@]}"
export TRUNK_OFFSET=$trunk
for i in 1 2; do
    branch_seeds=("$seed1" "$seed2")
    tail_seeds=("$seed3" "$seed4")
    train "$runner/fork.py" "$w42/shared/parent_rows.py" "branch$i" "$branch" "${branch_seeds[i-1]}" \
        --source sft --model-tag trunk --model-step "$trunk" --load-optimizer 1 "${parent[@]}"
    train "$w42/shared/trainer.py" "$runner/tail_rows.py" "tail$i" 50 "${tail_seeds[i-1]}" \
        --source sft --model-tag "branch$i" --model-step "$branch" --load-optimizer 0 \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --init-lr-frac 0.4 \
        --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
done
"$python" "$runner/trunk.py" "$root" blend "$slot"
stem=$root/results/$tag
"$python" -m scripts.evaluate --model "sft:$tag:0" --output "$stem.json" --save-outputs "$stem.predictions.jsonl"
"$python" "$runner/trunk.py" "$root" canary "$slot"
"$python" "$runner/trunk.py" "$root" publish "$slot" "$archive"
