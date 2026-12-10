#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$w25/runner/frozen.sha256"

phase=${1:?Pass sft, rl, or gate}
if [[ $phase == gate ]]; then
    if "$python" "$runner/report.py" gate "$root"; then
        exit 0
    fi
    if command -v scancel >/dev/null 2>&1; then
        for slot in cut20-sft cut20-rl; do
            if [[ -s $root/$slot.job-id ]]; then
                scancel "$(cat "$root/$slot.job-id")" || true
            fi
        done
        exit 0
    fi
    exit 1
fi

base=${2:?Pass cut10 or cut20}

if [[ $phase == sft ]]; then
    read -r seed < <("$python" "$runner/report.py" parameters "$base" sft "$SLURM_ARRAY_TASK_ID")
    out=$root/runs/$base-sft-s$seed
    mkdir -p "$out"
    exec 9>"$out/run.lock"
    flock -n 9
    test ! -e "$out/sft.done"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
    test "$(cat "$out/gpu.txt")" = "NVIDIA L40S, 46068 MiB, 560.35.03"
    echo "W55 SFT base=$base seed=$seed"

    export NANOCHAT_BASE_DIR=$out/nanochat W38_ROOT=$root W38_PARENT_SEQUENCE=512
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    mkdir -p "$NANOCHAT_BASE_DIR"
    for item in tokenizer data base_checkpoints; do
        ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item" 2>/dev/null ||
            test "$(readlink "$NANOCHAT_BASE_DIR/$item")" = "$root/nanochat/$item"
    done

    train_sft() {
        local stage=$1 wrapper=$2
        shift 2
        export W27_RECEIPT_DIR=$out/$stage
        mkdir -p "$W27_RECEIPT_DIR"
        "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
            "$root/shared/trainer.py" -- "$wrapper" --seed "$seed" --load-optimizer 0 \
            --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
    }

    base_step=$("$python" "$runner/report.py" base-step "$base")
    if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/parent/meta_001416.json ]]; then
        train_sft parent "$root/shared/parent_rows.py" --source base --model-tag "$base" --model-step "$base_step" \
            --output-tag parent --max-seq-len 512 --device-batch-size 12 --batch-size 192 \
            --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 \
            --stop-after 1416 --init-lr-frac 0.8 --save-every -1
    fi
    if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/tail/meta_000025.json ]]; then
        train_sft tail "$root/shared/w5-trainer.py" --source sft --model-tag parent --model-step 1416 \
            --output-tag tail --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
            --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 \
            --stop-after 25 --save-every 25 --init-lr-frac 0.4 \
            --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
    fi

    "$python" "$runner/report.py" verify-sft "$root" "$base" "$seed"
    stem=$root/results/$base-ctrl-s$seed
    "$python" "$root/shared/w5-capture.py" --model "sft:tail:25" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
    "$python" "$runner/report.py" archive-sft "$root" "$base" "$seed" "$archive"
    touch "$out/sft.done"
    exit 0
fi

if [[ $phase == rl ]]; then
    read -r arm seed math code save_every < <(
        "$python" "$runner/report.py" parameters "$base" rl "$SLURM_ARRAY_TASK_ID"
    )
    sft_out=$root/runs/$base-sft-s$seed
    test -f "$sft_out/sft.done"
    "$python" "$runner/report.py" verify-sft "$root" "$base" "$seed"

    tag=$base-$arm-s$seed
    out=$root/runs/$tag
    mkdir -p "$out"
    exec 9>"$out/run.lock"
    flock -n 9
    test ! -e "$out/rl.done"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
    echo "W55 RL base=$base arm=$arm seed=$seed math=$math code=$code save_every=$save_every"

    unset CUBLAS_WORKSPACE_CONFIG || true
    export NANOCHAT_BASE_DIR=$out/nanochat
    mkdir -p "$NANOCHAT_BASE_DIR"
    ln -sT "$root/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer" 2>/dev/null ||
        test "$(readlink "$NANOCHAT_BASE_DIR/tokenizer")" = "$root/nanochat/tokenizer"
    ln -sT "$root/nanochat/data" "$NANOCHAT_BASE_DIR/data" 2>/dev/null ||
        test "$(readlink "$NANOCHAT_BASE_DIR/data")" = "$root/nanochat/data"
    ln -sT "$sft_out/nanochat/chatsft_checkpoints" "$NANOCHAT_BASE_DIR/chatsft_checkpoints" 2>/dev/null ||
        test "$(readlink "$NANOCHAT_BASE_DIR/chatsft_checkpoints")" = "$sft_out/nanochat/chatsft_checkpoints"

    test ! -e "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag"
    "$python" -m scripts.chat_rl --source sft --model-tag tail --model-step 25 \
        --output-tag "$tag" --math-tokens "$math" --code-tokens "$code" \
        --save-every "$save_every" 2>&1 | tee "$out/rl.log"

    "$python" "$runner/report.py" select "$root" "$base" "$arm" "$seed" > "$root/results/$tag.selection.tmp"
    mv -T "$root/results/$tag.selection.tmp" "$root/results/$tag.selection.tsv"
    while read -r label step; do
        stem=$root/results/$tag-$label
        "$python" "$root/shared/w5-capture.py" --model "rl:$tag:$step" \
            --output "$stem.json" --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
    done < "$root/results/$tag.selection.tsv"
    "$python" "$runner/report.py" archive-rl "$root" "$base" "$arm" "$seed" "$archive"
    touch "$out/rl.done"
    exit 0
fi

exit 2
