#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export W38_ROOT=$root

train() {
    local stage=$1 wrapper=$2
    shift 2
    export W27_RECEIPT_DIR=$out/$stage
    mkdir -p "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$runner/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$wrapper" --seed "$seed" --load-optimizer 0 \
        --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
}

parent() {
    local wrapper=$root/shared/w5-trainer.py
    if (( seq >= 512 )); then wrapper=$runner/parent_rows.py; fi
    export W38_PARENT_SEQUENCE=$seq
    train parent "$wrapper" --source base --model-tag "$base" --model-step "$base_step" \
        --output-tag parent --max-seq-len "$seq" --device-batch-size "$micro" --batch-size "$batch" \
        --mixture "$mix" --num-iterations "$horizon" --stop-after "$parent_step" --init-lr-frac 0.8 --save-every -1
    test -s "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent/$(printf 'meta_%06d.json' "$parent_step")"
}

layout() {
    out=$root/runs/$1
    export NANOCHAT_BASE_DIR=$out/nanochat
    mkdir -p "$out"
    exec 9>"$out/run.lock"
    flock -n 9
    mkdir "$NANOCHAT_BASE_DIR"
    ln -sT "$root/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
    ln -sT "$root/nanochat/data" "$NANOCHAT_BASE_DIR/data"
    ln -sT "$root/nanochat/base_checkpoints" "$NANOCHAT_BASE_DIR/base_checkpoints"
}

block=${1:?Pass probe, fixed, supplement or reallocation}
if [[ $block == probe ]]; then
    sha256sum --quiet -c "$root/inputs.sha256"
    # Run the exact parent code path for each shape, including compilation and backward.
    for index in 0 3 6; do
        read -r base arm seed base_step seq micro batch parent_step horizon tail_stop mix < <(
            "$python" "$runner/report.py" parameters "$root" fixed "$index"
        )
        layout "probe-$seq"
        parent_step=24
        if [[ $seq == 1024 ]]; then
            (set -e; parent; touch "$out/probe.done") &
            pid=$!
            wait "$pid" || echo "Optional 1024 probe failed, see $out/parent.log"
        else
            parent
            touch "$out/probe.done"
        fi
    done
    "$python" "$runner/report.py" probe "$root" | tee "$root/probe.json"
    exit
fi

read -r base arm seed base_step seq micro batch parent_step horizon tail_stop mix < <(
    "$python" "$runner/report.py" parameters "$root" "$block" "$SLURM_ARRAY_TASK_ID"
)
echo "W38 $block $base $arm seed=$seed parent=$parent_step tail=$tail_stop"
layout "$base-$arm-s$seed"
if [[ $seq == 1024 ]] && ! "$python" "$runner/report.py" run1024 "$root"; then
    touch "$out/skipped"
    exit
fi
if [[ $block == reallocation ]]; then
    sha256sum --quiet -c "$root/pretrain/$base/output.sha256"
fi
"$python" "$runner/report.py" base "$root" "$base" > "$out/base.json"
parent
train tail "$root/shared/w5-trainer.py" --source sft --model-tag parent --model-step "$parent_step" \
    --output-tag tail --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after "$tail_stop" --save-every 25 \
    --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
for step in 50 75 100; do
    if (( step > tail_stop )); then break; fi
    stem=$out/tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/done"
