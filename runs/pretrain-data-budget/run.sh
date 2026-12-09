#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arm=${arms[0]}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
exec 9>"$out/run.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
if [[ $arm != control ]]; then
    sha256sum -c "$root/variants.sha256"
fi
for item in data tokenizer; do
    link=$NANOCHAT_BASE_DIR/$item
    ln -sT "$corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$corpus/$item"
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
launch=("$venv/bin/torchrun" --standalone --nproc_per_node=4)
if [[ ! -e $out/base.done ]]; then
    directory=$NANOCHAT_BASE_DIR/base_checkpoints/$arm
    shopt -s nullglob
    checkpoints=("$directory"/complete_*)
    resume=()
    latest=0
    if (( ${#checkpoints[@]} )); then
        marker=${checkpoints[-1]}
        latest=$((10#${marker##*_}))
        resume=(--resume-from-step="$latest")
    fi
    if (( latest < steps )); then
        "${launch[@]}" "$runner/resume.py" "$repo/scripts/base_train.py" \
            --depth=14 --max-seq-len=1024 --window-pattern=L \
            --mixture="$("$python" "$runner/verify.py" mixture "$root" "$arm")" \
            --batch-size=512 --num-iterations="$steps" --model-tag="$arm" \
            --warmdown-ratio=0.25 --save-every=1000 --device-batch-size=32 "${resume[@]}" \
            2>&1 | tee -a "$out/base.log"
    fi
    "$python" "$runner/verify.py" base "$root" "$arm" > "$out/base.json.tmp"
    mv "$out/base.json.tmp" "$out/base.json"
    touch "$out/base.done"
fi
"${launch[@]}" "$root/shared/bpb.py" "base:$arm:$steps" "$out/bpb.json"
