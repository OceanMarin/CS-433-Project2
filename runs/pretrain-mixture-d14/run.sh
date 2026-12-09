#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arm=${arms[SLURM_ARRAY_TASK_ID]}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
exec 9>"$out/run.lock"
flock -n 9
for item in data tokenizer; do
    link=$NANOCHAT_BASE_DIR/$item
    ln -sT "$corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$corpus/$item"
done
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
launch=("$venv/bin/torchrun" --standalone --nproc_per_node=4)
if [[ ! -s $out/base.json ]]; then
    "${launch[@]}" -m scripts.base_train -- --depth=14 --max-seq-len=1024 --window-pattern=L \
        --mixture="$(mixture_for "$arm")" --batch-size=512 --num-iterations="$steps" --model-tag="$arm" \
        --warmdown-ratio=0.25 --save-every=1000 --device-batch-size=32 2>&1 | tee "$out/base.log"
    "$python" "$runner/verify.py" base "$root" "$arm" "$(mixture_for "$arm")" > "$out/base.json.tmp"
    mv "$out/base.json.tmp" "$out/base.json"
fi
"${launch[@]}" "$runner/bpb.py" "base:$arm:$steps" "$out/bpb.json"
