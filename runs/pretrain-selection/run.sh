#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

arm=${arms[SLURM_ARRAY_TASK_ID]}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
exec 9>"$out/base.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum -c "$root/source.sha256"
for item in data tokenizer; do
    link=$NANOCHAT_BASE_DIR/$item
    ln -sT "$corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$corpus/$item"
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
launch=("$venv/bin/torchrun" --standalone --nproc_per_node=4)
mixture="fineweb_selection_$arm:0.2,finemath_fullbudget:0.4,codeparrot_fullbudget:0.4"
if [[ ! -s $out/base.json ]]; then
    "${launch[@]}" -m scripts.base_train -- --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture="$mixture" --batch-size=512 --device-batch-size=32 --num-iterations=6977 \
        --model-tag="$arm" --warmdown-ratio=0.25 --save-every=1000 2>&1 | tee "$out/base.log"
    "$python" "$runner/verify.py" base "$root" "$arm" > "$out/base.json.tmp"
    mv -T "$out/base.json.tmp" "$out/base.json"
fi
"${launch[@]}" "$root/shared/bpb.py" "base:$arm:6977" "$out/bpb.json"
if [[ $arm == rule ]]; then
    existing=/scratch/bche/cs433-pretrain-mixture-full-b151a71/fineweb/bpb.json
    if [[ -s $existing ]]; then
        cp "$existing" "$root/fineweb-reference-bpb.json"
    else
        "${launch[@]}" "$root/shared/bpb.py" "$reference:6977" "$root/fineweb-reference-bpb.json"
    fi
fi
touch "$out/base.done"
