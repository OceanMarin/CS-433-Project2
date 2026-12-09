#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/train-job-id"
sha256sum -c "$final/source.sha256"
sha256sum -c "$check/source.sha256"
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
cp "$final/shared/"*.py "$root/shared/"
cp "$check/w2-d14/bpb.json" "$root/shared/w2-bpb.json"
mixtures=()
for arm in "${arms[@]}"; do
    mixtures+=("$(mixture_for "$arm")")
done
NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" "${mixtures[@]}" > "$root/preflight.json.tmp"
mv "$root/preflight.json.tmp" "$root/preflight.json"
sha256sum "$repo/scripts/"{base_train,chat_sft}.py "$repo/nanochat/"{gpt,common,dataloader}.py \
    "$root/shared/"*.py "$root/shared/w2-bpb.json" "$root/preflight.json" \
    "$runner/"*.py "$runner/"*.sh > "$root/source.sha256"
