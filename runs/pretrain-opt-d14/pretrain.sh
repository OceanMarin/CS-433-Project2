#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arm=${W19_ARM:?}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
exec 9>"$out/base.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
launch=("$venv/bin/torchrun" --standalone --nproc_per_node=4)
if [[ ! -s $out/base.json ]]; then
    entry=(-m scripts.base_train --)
    if [[ $arm == *-s123 ]]; then
        mkdir -p "$out/initialization"
        entry=("$root/shared/initialize.py" "$repo/scripts/base_train.py"
               --init-seed=123 --init-audit-dir="$out/initialization")
    fi
    flags=$("$python" "$runner/verify.py" flags "$root" "$arm")
    read -r -a flags <<< "$flags"
    "${launch[@]}" "${entry[@]}" "${flags[@]}" --max-seq-len=1024 --window-pattern=L \
        --mixture=fineweb:0.2,finemath_fullbudget:0.4,codeparrot_fullbudget:0.4 \
        --model-tag="$arm" --warmdown-ratio=0.25 --device-batch-size=32 --save-every=2000 \
        2>&1 | tee "$out/base.log"
    "$python" "$runner/verify.py" base "$root" "$arm" > "$out/base.json.tmp"
    mv -T "$out/base.json.tmp" "$out/base.json"
fi
"${launch[@]}" "$runner/bpb.py" "base:$arm:$steps" "$out/bpb.json" "$root/preflight.json"
touch "$out/base.done"
