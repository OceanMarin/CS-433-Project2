#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/pretrain-inputs.sha256"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv
nvidia-smi topo -m
exec 9>"$root/pretrain.lock"
flock -n 9

# All three schedules use the same node, devices and rank layout.
for base in full cut10 cut20; do
    case "$base" in
        full) step=4737 ;;
        cut10) step=4263 ;;
        cut20) step=3789 ;;
    esac
    out=$root/pretrain/$base
    export NANOCHAT_BASE_DIR=$out/nanochat
    directory=$NANOCHAT_BASE_DIR/base_checkpoints/$base
    mkdir -p "$NANOCHAT_BASE_DIR"
    for item in tokenizer data; do
        link=$NANOCHAT_BASE_DIR/$item
        ln -sT "$corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$corpus/$item"
    done
    if [[ -s $out/output.sha256 ]]; then
        sha256sum --quiet -c "$out/output.sha256"
        continue
    fi
    shopt -s nullglob
    checkpoints=("$directory"/complete_*)
    latest=0
    resume=()
    if (( ${#checkpoints[@]} )); then
        marker=${checkpoints[-1]}
        latest=$((10#${marker##*_}))
        resume=(--resume-from-step="$latest")
    fi
    if (( latest < step )); then
        "$torchrun" --standalone --nproc_per_node=4 -- "$runner/resume.py" "$repo/scripts/base_train.py" \
            --depth=14 --max-seq-len=1024 --window-pattern=L --mixture="$mixture" --batch-size=512 \
            --device-batch-size=32 --num-iterations="$step" --warmdown-ratio=0.25 \
            --save-every=1000 --model-tag="$base" "${resume[@]}" 2>&1 | tee -a "$out/base.log"
    fi
    stem=$(printf '%06d' "$step")
    sha256sum "$directory"/{model_"$stem".pt,meta_"$stem".json} > "$out/output.tmp"
    link=$root/nanochat/base_checkpoints/$base
    ln -sT "$directory" "$link" 2>/dev/null || test "$(readlink "$link")" = "$directory"
    "$python" "$runner/report.py" base "$root" "$base" > "$out/base.json"
    mv "$out/output.tmp" "$out/output.sha256"
done
