#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{shared,results,logs,runs,pretrain,selection} "$NANOCHAT_BASE_DIR"/{base_checkpoints,data}
exec 8>"$root/preflight.lock"
flock -n 8
test ! -e "$root/preflight.json"

link() {
    local name=$1 target=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}

base=$w2/d14/nanochat/base_checkpoints/d14
repeat=$w13/mixed-s123/nanochat/base_checkpoints/mixed-s123
link "$NANOCHAT_BASE_DIR/base_checkpoints/w2" "$base"
link "$NANOCHAT_BASE_DIR/base_checkpoints/s123" "$repeat"
link "$NANOCHAT_BASE_DIR/tokenizer" "$(readlink -f "$final/nanochat/tokenizer")"
link "$NANOCHAT_BASE_DIR/data/sft" "$final/nanochat/data/sft"
awk '$2 ~ /\/shared\/|\/scripts\/chat_sft\.py$/ {print}' "$final/source.sha256" | sha256sum -c -
awk '$2 ~ /\/scripts\/base_train\.py$|\/nanochat\/gpt\.py$/ {print}' "$w13/source.sha256" | sha256sum -c -
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
cmp "$runner/adapter.py" "$w27/runner/adapter.py"
for file in trainer.py combo_reference.py w5-capture.py w5-trainer.py; do
    cp "$final/shared/$file" "$root/shared/$file"
done
{
    sha256sum "$base"/{meta_004737.json,model_004737.pt} "$repeat"/{meta_004737.json,model_004737.pt}
    sha256sum "$NANOCHAT_BASE_DIR"/tokenizer/{tokenizer.pkl,token_bytes.pt}
    for name in gsm8k mbpp tinygsm metamathqa; do
        sha256sum "$NANOCHAT_BASE_DIR/data/sft/$name"/{manifest.json,train.jsonl,val.jsonl}
    done
} > "$root/inputs.sha256"
{
    sha256sum "$mixture" "$w2/inputs.json"
    for name in fineweb finemath_fullbudget codeparrot_fullbudget; do
        sha256sum "$corpus/data/$name/manifest.json"
    done
} > "$root/pretrain-inputs.sha256"
"$python" "$runner/report.py" preflight "$root" "$w2/inputs.json" "$final" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
sha256sum "$repo"/scripts/{chat_sft,base_train,evaluate}.py "$repo/nanochat/gpt.py" \
    "$runner/"*.py "$runner/"*.sh "$root/shared/"*.py "$root/preflight.json" "$root/selection/"*.json > "$root/source.sha256"
