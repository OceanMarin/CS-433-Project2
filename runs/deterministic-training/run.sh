#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version --format=csv
nvidia-smi topo -m

start_run() {
    local label=$1 stage=$2 mode=$3
    out=$root/$label
    mkdir "$out"
    export NANOCHAT_BASE_DIR=$out/nanochat W27_RECEIPT_DIR=$out/environment
    export TORCHINDUCTOR_CACHE_DIR=$root/cache/$stage-$mode/inductor
    export TRITON_CACHE_DIR=$root/cache/$stage-$mode/triton
    mkdir -p "$NANOCHAT_BASE_DIR" "$W27_RECEIPT_DIR"
    ln -sT "$corpus/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
    if [[ $stage == base ]]; then
        ln -sT "$corpus/data" "$NANOCHAT_BASE_DIR/data"
    else
        mkdir -p "$NANOCHAT_BASE_DIR/data" "$NANOCHAT_BASE_DIR/base_checkpoints"
        ln -sT "$final/nanochat/data/sft" "$NANOCHAT_BASE_DIR/data/sft"
        ln -sT "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/d14"
    fi
    nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version --format=csv > "$out/gpu.csv"
    nvidia-smi topo -m > "$out/topology.txt"
}

launch() {
    local ranks=$1
    shift
    "$venv/bin/torchrun" --standalone --nproc_per_node="$ranks" -- "$runner/adapter.py" "$@"
}

pretrain() {
    local label=$1 mode=$2
    start_run "$label" base "$mode"
    launch 4 "$mode" "$repo/scripts/base_train.py" --base-stop-after "$probe_steps" -- \
        --depth 14 --max-seq-len 1024 --window-pattern L --mixture "$w2/runner/configs/mixtures/fullbudget-pretrain.json" \
        --batch-size 512 --device-batch-size 32 --num-iterations 4737 --warmdown-ratio 0.25 \
        --eval-every -1 --sample-every -1 --save-every -1 --model-tag d14 2>&1 | tee "$out/train.log"
    "$python" "$runner/report.py" capture "$root" "$label" base "$mode" "$probe_steps"
}

sft() {
    local mode=$1 seed=$2
    shift 2
    launch 1 "$mode" "$final/shared/trainer.py" -- "$final/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}

parent() {
    local label=$1 mode=$2 seed=$3 stop=$4
    start_run "$label" parent "$mode"
    sft "$mode" "$seed" --source base --model-tag d14 --model-step 4737 --output-tag "double-s$seed" \
        --mixture "$parent_mix" --num-iterations 2220 --stop-after "$stop" \
        --init-lr-frac 0.8 --save-every -1 2>&1 | tee "$out/train.log"
    "$python" "$runner/report.py" capture "$root" "$label" parent "$mode" "$stop" "$seed"
}

tail() {
    local seed=$1 parent_label=$2 step stem
    start_run "tail-s$seed" tail deterministic
    mkdir -p "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
    ln -sT "$root/$parent_label/nanochat/chatsft_checkpoints/double-s$seed" \
        "$NANOCHAT_BASE_DIR/chatsft_checkpoints/double-s$seed"
    sft deterministic "$seed" --source sft --model-tag "double-s$seed" --model-step "$parent_steps" --output-tag "t-s$seed" \
        --mixture "$tail_mix" --num-iterations 150 --stop-after 100 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 2>&1 | tee "$out/train.log"
    "$python" "$runner/report.py" capture "$root" "tail-s$seed" tail deterministic 100 "$seed"
    for step in 50 75 100; do
        stem=$root/results/t-s$seed-$step
        "$python" "$final/shared/w5-capture.py" --model "sft:t-s$seed:$step" --output "$stem.json" \
            --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
    done
}

case "${1:?Pass base, parent or tail}" in
    base)
        pretrain base-default default
        pretrain base-a deterministic
        pretrain base-b deterministic
        "$python" "$runner/report.py" pair "$root" base
        ;;
    parent)
        parent parent-default default 1 "$probe_steps"
        parent parent-a deterministic 1 "$parent_steps"
        parent parent-b deterministic 1 "$parent_steps"
        "$python" "$runner/report.py" pair "$root" parent
        "$python" "$runner/report.py" gate "$root" parent
        ;;
    tail)
        "$python" "$runner/report.py" gate "$root" parent
        seeds=(1 2 42)
        seed=${seeds[SLURM_ARRAY_TASK_ID]}
        parent_label=parent-a
        if [[ $seed != 1 ]]; then
            parent_label=parent-s$seed
            parent "$parent_label" deterministic "$seed" "$parent_steps"
        fi
        tail "$seed" "$parent_label"
        ;;
    *) exit 2 ;;
esac
