#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{shared,logs,results,selection} "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints,data/sft}
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"

link() {
    local name=$1 target=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}

test "$(readlink -f "$final/nanochat/base_checkpoints/d14")" = "$base"
link "$NANOCHAT_BASE_DIR/base_checkpoints/d14" "$base"
link "$NANOCHAT_BASE_DIR/tokenizer" "$(readlink -f "$final/nanochat/tokenizer")"
for name in gsm8k mbpp tinygsm metamathqa; do
    link "$NANOCHAT_BASE_DIR/data/sft/$name" "$(readlink -f "$final/nanochat/data/sft/$name")"
done
awk '$2 ~ /\/shared\/|\/scripts\/chat_sft\.py$/ {print}' "$final/source.sha256" | sha256sum -c -
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
for file in trainer.py combo_reference.py w5-capture.py w5-trainer.py; do
    cp "$final/shared/$file" "$root/shared/$file"
done
test -f "$scout/prepared"
link "$NANOCHAT_BASE_DIR/data/rl" "$scout/nanochat/data/rl"
sha256sum -c "$runner/rl-frozen.sha256"
{
    sha256sum "$base"/{model_004737.pt,meta_004737.json} "$NANOCHAT_BASE_DIR"/tokenizer/{tokenizer.pkl,token_bytes.pt}
    sha256sum "$NANOCHAT_BASE_DIR"/data/sft/*/{manifest.json,train.jsonl,val.jsonl}
    sha256sum "$NANOCHAT_BASE_DIR"/data/rl/{tinygsm,mbpp}/{manifest.json,train.jsonl,val.jsonl}
} > "$root/inputs.sha256"
sha256sum "$repo/scripts/chat_sft.py" "$root/shared/"*.py "$runner/"*.sh "$runner/"*.py > "$root/source.sha256"
if [[ -f $runner/profile ]]; then
    sha256sum "$runner/profile" >> "$root/source.sha256"
fi
"$python" "$runner/report.py" preflight "$root" "$final" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
