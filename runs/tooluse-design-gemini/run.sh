#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phase=${1:?Pass screen, extend, or gate}
sha256sum --quiet -c "$root/source.sha256"
export W46_ROOT=$root

if [[ $phase == gate ]]; then
    sha256sum --quiet -c "$root/parents.sha256"
    if "$python" "$runner/report.py" gate "$root"; then
        if command -v scancel >/dev/null 2>&1 && [[ -s $root/extend-job-id ]]; then
            ext=$(cat "$root/extend-job-id")
            for idx in $("$python" "$runner/report.py" gate-drop-indices "$root"); do
                scancel "${ext}_${idx}" || true
            done
        fi
        exit 0
    fi
    if command -v scancel >/dev/null 2>&1 && [[ -s $root/extend-job-id ]]; then
        scancel "$(cat "$root/extend-job-id")" && exit 0
    fi
    exit 1
fi

sha256sum --quiet -c "$root/inputs.sha256"
read -r arm seed < <(
    "$python" "$runner/report.py" parameters "$root" "$phase" "$SLURM_ARRAY_TASK_ID"
)
export W46_ARM=$arm

out=$root/runs/$arm-s$seed
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test ! -e "$out/done"

if [[ $phase == extend ]] && ! "$python" "$runner/report.py" gate-allows "$root" "$arm"; then
    touch "$out/skipped"
    echo "Gate rejected arm=$arm; skipping seed=$seed"
    exit 0
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"

export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
ln -sT "$root/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sT "$root/nanochat/data" "$NANOCHAT_BASE_DIR/data"
ln -sT "$root/nanochat/base_checkpoints" "$NANOCHAT_BASE_DIR/base_checkpoints"

train() {
    local stage=$1 wrapper=$2
    shift 2
    export W27_RECEIPT_DIR=$out/$stage
    mkdir -p "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$runner/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$wrapper" --seed "$seed" --val-every -1 --run dummy "$@" \
        2>&1 | tee "$out/$stage.log"
}

evaluate() {
    local model=$1 stem=$2
    "$python" "$root/shared/w5-capture.py" --model "$model" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
}

echo "W46 phase=$phase arm=$arm seed=$seed"
if [[ $arm == parent_curric ]]; then
    read -r p1_mix p1_horizon p1_stop p1_seq p1_micro p1_batch < <(
        "$python" "$runner/report.py" parent1-args "$root" "$arm"
    )
    read -r p2_mix p2_horizon p2_stop p2_seq p2_micro p2_batch p2_lr p2_wd < <(
        "$python" "$runner/report.py" parent2-args "$root" "$arm"
    )
    train parent1 "$root/shared/w5-trainer.py" \
        --source base --model-tag d14 --model-step 4737 --output-tag parent1 \
        --load-optimizer 0 --max-seq-len "$p1_seq" --device-batch-size "$p1_micro" --batch-size "$p1_batch" \
        --mixture "$p1_mix" --num-iterations "$p1_horizon" --stop-after "$p1_stop" --init-lr-frac 0.8 --save-every -1
    train parent "$root/shared/w5-trainer.py" \
        --source sft --model-tag parent1 --model-step "$p1_stop" --output-tag parent \
        --load-optimizer 1 --max-seq-len "$p2_seq" --device-batch-size "$p2_micro" --batch-size "$p2_batch" \
        --mixture "$p2_mix" --num-iterations "$p2_horizon" --stop-after "$p2_stop" \
        --init-lr-frac "$p2_lr" --warmdown-ratio "$p2_wd" \
        --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --save-every -1
    parent_step=$p2_stop
    "$python" "$runner/report.py" verify-parent "$root" "$arm" "$seed"
    evaluate "sft:parent:$parent_step" "$out/parent"
else
    origin=$("$python" "$runner/report.py" reused-parent-dir "$root" "$arm" "$seed")
    grep -F "$origin/" "$root/parents.sha256" | sha256sum --quiet -c -
    mkdir -p "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent"
    ln -sT "$origin/nanochat/chatsft_checkpoints/parent/model_001416.pt" \
        "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent/model_001416.pt"
    ln -sT "$origin/nanochat/chatsft_checkpoints/parent/meta_001416.json" \
        "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent/meta_001416.json"
    ln -sT "$origin/parent" "$out/parent_receipt"
    parent_step=1416
    "$python" "$runner/report.py" verify-parent "$root" "$arm" "$seed"
    if [[ $phase == screen && $arm == tail_clean_stacked ]]; then
        evaluate "sft:parent:$parent_step" "$out/parent"
    fi
fi

read -r t_mix t_horizon t_stop t_seq t_micro t_batch t_lr t_wrapper < <(
    "$python" "$runner/report.py" tail-args "$root" "$arm"
)
tail_wrapper=$root/shared/w5-trainer.py
if [[ $t_wrapper == tail_select ]]; then
    tail_wrapper=$runner/tail_select.py
fi

train tail "$tail_wrapper" \
    --source sft --model-tag parent --model-step "$parent_step" --output-tag tail \
    --load-optimizer 0 --max-seq-len "$t_seq" --device-batch-size "$t_micro" --batch-size "$t_batch" \
    --mixture "$t_mix" --num-iterations "$t_horizon" --stop-after "$t_stop" --save-every 25 \
    --init-lr-frac "$t_lr" --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02

for step in 25 50 75 100; do
    evaluate "sft:tail:$step" "$out/tail-$step"
done
touch "$out/done"
