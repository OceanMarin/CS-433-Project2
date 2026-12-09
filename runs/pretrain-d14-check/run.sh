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
if [[ ! -e $out/base.done ]]; then
    entry=(-m scripts.base_train --)
    if [[ $arm == mixed-s123 ]]; then
        mkdir -p "$out/initialization"
        entry=("$runner/initialize.py" "$repo/scripts/base_train.py"
               --init-seed=123 --init-audit-dir="$out/initialization")
    fi
    "${launch[@]}" "${entry[@]}" --depth=14 --max-seq-len=1024 --window-pattern=L \
        --mixture="$(mixture_for "$arm")" --batch-size=512 --num-iterations="$steps" --model-tag="$arm" \
        --warmdown-ratio=0.25 --save-every=1000 --device-batch-size=32 2>&1 | tee "$out/base.log"
    "$python" "$runner/verify.py" base "$root" "$arm" "$(mixture_for "$arm")" > "$out/base.json"
    touch "$out/base.done"
fi

"${launch[@]}" "$runner/bpb.py" "base:$arm:$steps" "$out/bpb.json"

score_control() (
    label=$1
    checkpoint_dir=$2
    control=$root/$label
    mkdir -p "$control/nanochat/base_checkpoints"
    [[ ! -s $control/bpb.json ]] || exit 0
    export NANOCHAT_BASE_DIR=$control/nanochat
    for pair in "base_checkpoints/$label:$checkpoint_dir" "data:$corpus/data" "tokenizer:$corpus/tokenizer"; do
        link=$NANOCHAT_BASE_DIR/${pair%%:*}
        target=${pair#*:}
        ln -sT "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
    done
    "${launch[@]}" "$runner/bpb.py" "base:$label:$steps" "$control/bpb.json"
)

if [[ $arm == mixed-s123 ]]; then
    score_control w2-d14 "$w2/d14/nanochat/base_checkpoints/d14"
fi
