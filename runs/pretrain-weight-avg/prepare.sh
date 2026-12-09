#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared" "$root/pretrain/nanochat/base_checkpoints"
exec 9>"$root/prepare.lock"
flock -n 9
if [[ -s $root/preflight.json ]]; then
    sha256sum -c "$root/source.sha256"
    cat "$root/preflight.json"
    exit 0
fi

sha256sum -c "$final/source.sha256"
sha256sum -c "$d14check/source.sha256"
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
cp "$final/shared/"*.py "$root/shared/"
cp "$d14check/runner/verify.py" "$root/shared/d14_verify.py"
cp "$w2/seed-study/runner/heldout_bpb.py" "$root/shared/heldout_bpb.py"

export NANOCHAT_BASE_DIR=$root/pretrain/nanochat
for item in data tokenizer; do
    link_read_only_input "$corpus/$item" "$NANOCHAT_BASE_DIR/$item"
done
link_read_only_input "$w2/d14/nanochat/base_checkpoints/d14" "$NANOCHAT_BASE_DIR/base_checkpoints/w2"
echo "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e  $NANOCHAT_BASE_DIR/base_checkpoints/w2/model_004737.pt" | sha256sum -c
CUDA_VISIBLE_DEVICES='' "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json.tmp"
sha256sum "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" "$repo/nanochat/gpt.py" \
    "$root/shared/"*.py "$runner/"*.sh "$runner/"*.py > "$root/source.sha256"
mv -T "$root/preflight.json.tmp" "$root/preflight.json"
cat "$root/preflight.json"
