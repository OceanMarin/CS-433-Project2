#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/results"
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"
sha256sum -c "$final/source.sha256"
for script in "$runner/"*.sh; do bash -n "$script"; done
for name in tokenizer.pkl token_bytes.pt; do
    cmp "$corpus/tokenizer/$name" "$final/nanochat/tokenizer/$name"
done
test "$(readlink -f "$final/nanochat/base_checkpoints/d14")" = "$(readlink -f "$base")"
printf '%s  %s\n' bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e \
    "$base/model_004737.pt" | sha256sum -c -
sha256sum "$runner/"*.{py,sh} "$repo/scripts/"{base_train,chat_sft,evaluate}.py \
    "$repo/nanochat/"{gpt,optim,common,flash_attention,dataloader,datapipe,engine,checkpoint_manager}.py \
    "$repo/tasks/registry.py" "$repo/solvers/default.py" "$repo/tasks/eval_suite.py" \
    "$final/shared/"*.py "$base/meta_004737.json" "$w2/inputs.json" \
    "$corpus/tokenizer/"{tokenizer.pkl,token_bytes.pt} "$repo/data/val/"{code_val,math_val}.jsonl \
    "$final/results/"t-s{1,2,42}-{50,75,100}.{json,predictions.jsonl} > "$root/source.sha256"
export NANOCHAT_BASE_DIR=$corpus
"$python" "$runner/report.py" preflight "$root" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
