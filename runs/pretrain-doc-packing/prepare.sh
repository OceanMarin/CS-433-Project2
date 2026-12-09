#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{logs,shared}
exec 9>"$root/prepare.lock"
flock -n 9
case "${1:-new}" in
    new) test ! -e "$root/pair-job-id" ;;
    extend)
        test -s "$root/pair-job-id"
        pair=$(cat "$root/pair-job-id")
        [[ $(squeue -h -j "$pair" -o '%T %r') == 'PENDING JobHeldUser' ]]
        ;;
    *) exit 2 ;;
esac
sha256sum -c "$final/source.sha256"
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
cp "$final/shared/"*.py "$root/shared/"
for arm in pilot "${arms[@]}"; do
    base_dir=$root/$arm/nanochat
    mkdir -p "$base_dir"
    for item in data tokenizer; do
        link=$base_dir/$item
        ln -sT "$corpus/$item" "$link" 2>/dev/null || test "$(readlink "$link")" = "$corpus/$item"
    done
done
inputs=(
    "$repo"/scripts/{base_train,chat_sft,evaluate}.py
    "$repo"/nanochat/{dataloader,gpt,flash_attention,tokenizer,compute}.py
    "$mixture" "$w2/inputs.json" "$root/shared/"*.py "$runner/"*.{py,sh} "$runner/audit.json"
    "$runner/packing-audit.json"
)
sha256sum "${inputs[@]}" > "$root/source.sha256"
NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
NANOCHAT_BASE_DIR=$corpus "$base_python" "$runner/check_mask.py"
mv "$root/preflight.json.tmp" "$root/preflight.json"
