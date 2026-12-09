#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/preflight.json"
sha256sum --quiet -c "$final/source.sha256"
sha256sum --quiet -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
cp "$final/shared/"*.py "$root/shared/"
cp "$strict" "$root/shared/strict-adapter.py"
cmp "$strict" "$root/shared/strict-adapter.py"
for seed in "${base_seeds[@]}"; do
for name in "${arms[@]}"; do
    arm=$name-s$seed
    mkdir -p "$root/$arm/nanochat"
    for item in data tokenizer; do
        link=$root/$arm/nanochat/$item
        if [[ ! -L $link ]]; then ln -sT "$corpus/$item" "$link"; fi
        test "$(readlink "$link")" = "$corpus/$item"
    done
done
done
for script in "$runner/"*.sh; do bash -n "$script"; done
NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.tmp"
sha256sum "$repo/scripts/"{base_train,chat_sft,evaluate}.py \
    "$repo/nanochat/"{common,compute,dataloader,datapipe,dataset,engine,flash_attention,gpt,optim,tokenizer}.py \
    "$repo/solvers/default.py" "$repo/tasks/"{eval_suite,registry}.py "$repo/data/val/"*.jsonl \
    "$w2/runner/configs/mixtures/fullbudget-pretrain.json" "$w2/inputs.json" \
    "$w2/d14/nanochat/base_checkpoints/d14/"meta_*.json \
    "$corpus/tokenizer/"* "$corpus/data/"*/manifest.json \
    "$root/shared/"*.py "$runner/"*.py "$runner/"*.sh > "$root/source.sha256"
mv "$root/preflight.tmp" "$root/preflight.json"
