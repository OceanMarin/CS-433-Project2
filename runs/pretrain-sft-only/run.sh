#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arm=${1:?Expected study arm}
seed=${arm##*-s}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat W39_ARM=$arm
exec 9>"$out/base.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=uuid,pci.bus_id,name,memory.total,driver_version --format=csv > "$out/base-gpu.csv"
cat "$out/base-gpu.csv"
launch=("$python" -m torch.distributed.run --standalone --nproc_per_node=4)

if [[ ! -s $NANOCHAT_BASE_DIR/base_checkpoints/$arm/meta_004737.json ]]; then
    mkdir -p "$out/initialization"
    "${launch[@]}" "$runner/schedule_train.py" --depth=14 --max-seq-len=1024 --window-pattern=L \
        --init-seed="$seed" --init-audit-dir="$out/initialization" \
        --mixture="$("$python" "$runner/verify.py" mixture "$root" "$arm")" \
        --batch-size=512 --device-batch-size=32 --num-iterations="$steps" \
        --warmdown-ratio=0.25 --save-every=1000 --model-tag="$arm" 2>&1 | tee "$out/base.log"
fi
"$python" "$runner/verify.py" base "$root" "$arm" > "$out/base.tmp"
mv "$out/base.tmp" "$out/base.json"
"${launch[@]}" "$runner/bpb.py" "base:$arm:$steps" "$out/bpb.json"
touch "$out/base.done"
