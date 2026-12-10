#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arm=$W17_ARM
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
exec 9>"$out/train.lock"
flock -n 9
sha256sum -c "$root/arm-source.sha256"
for item in data tokenizer; do
    target=$root/corpus/$item
    link=$NANOCHAT_BASE_DIR/$item
    ln -sT "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
done
launch=("$venv/bin/torchrun" --standalone --nproc_per_node=4)
entry=(-m scripts.base_train --)
if [[ $arm == *-s123 ]]; then
    mkdir -p "$out/initialization"
    entry=("$root/shared/initialize.py" "$repo/scripts/base_train.py"
           --init-seed=123 --init-audit-dir="$out/initialization")
fi
if [[ ! -s $out/base.json ]]; then
    mixture=$("$python" "$runner/base.py" mixture "$root" "$arm")
    "${launch[@]}" "${entry[@]}" --depth=14 --max-seq-len=1024 --window-pattern=L \
        --mixture="$mixture" --batch-size=512 --num-iterations="$steps" --model-tag="$arm" \
        --warmdown-ratio=0.25 --save-every=1000 --device-batch-size=32
    "$python" "$runner/base.py" verify "$root" "$arm" > "$out/base.json.tmp"
    mv -T "$out/base.json.tmp" "$out/base.json"
fi
"${launch[@]}" "$root/shared/bpb.py" "base:$arm:$steps" "$out/bpb.json"
touch "$out/base.done"
