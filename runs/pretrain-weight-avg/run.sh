#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export NANOCHAT_BASE_DIR=$root/pretrain/nanochat
exec 9>"$root/pretrain/run.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [[ ! -s $root/pretrain/base.json ]]; then
    resume=()
    raw=$NANOCHAT_BASE_DIR/base_checkpoints/raw
    # A packing sidecar is written atomically after its native checkpoint is complete.
    for update in 004000 003000 002000 001000; do
        if [[ -s $raw/packing_$update.pt ]]; then
            test -s "$raw/meta_$update.json" -a -s "$raw/model_$update.pt" -a -s "$raw/optim_${update}_rank0.pt"
            resume=(--resume-from-step="$((10#$update))")
            break
        fi
    done
    "$python" "$runner/average_train.py" --depth=14 --max-seq-len=1024 --window-pattern=L \
        --mixture="$mixture" --batch-size=512 --num-iterations="$steps" --model-tag=raw \
        --warmdown-ratio=0.25 --final-lr-frac=0.05 --save-every=1000 --device-batch-size=32 \
        "${resume[@]}" 2>&1 | tee -a "$root/pretrain/base.log"
    "$python" "$runner/verify.py" bases "$root" > "$root/pretrain/base.json.tmp"
    mv -T "$root/pretrain/base.json.tmp" "$root/pretrain/base.json"
fi
if [[ ! -s $root/pretrain/bpb.json ]]; then
    "$python" "$runner/bpb.py" "$root/pretrain/bpb.json"
fi
"$python" "$runner/verify.py" select "$root" > "$root/selection.json.tmp"
mv -T "$root/selection.json.tmp" "$root/selection.json"
cat "$root/selection.json"
