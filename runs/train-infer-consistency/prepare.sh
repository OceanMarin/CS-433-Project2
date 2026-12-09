#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
w20=/scratch/bche/cs433-sft-tail-w20-24da165
mkdir -p "$root"/{shared,logs,results,selection} "$NANOCHAT_BASE_DIR"/{chatsft_checkpoints,data/sft}
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"

link() {
    local name=$1 target=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}

link "$NANOCHAT_BASE_DIR/tokenizer" "$final/nanochat/tokenizer"
for source in "$final/nanochat/data/sft/"*; do
    link "$NANOCHAT_BASE_DIR/data/sft/$(basename "$source")" "$source"
done
for seed in 1 2 42; do
    link "$NANOCHAT_BASE_DIR/chatsft_checkpoints/double-s$seed" "$final/nanochat/chatsft_checkpoints/double-s$seed"
done
link "$NANOCHAT_BASE_DIR/chatsft_checkpoints/t-s1" "$final/nanochat/chatsft_checkpoints/t-s1"
awk '$2 ~ /\/shared\/|\/scripts\/chat_sft\.py$/ {print}' "$final/source.sha256" | sha256sum -c -
awk '$2 ~ /\/shared\/w20-trainer\.py$/ {print}' "$w20/source.sha256" | sha256sum -c -
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
for file in trainer.py combo_reference.py w5-capture.py w5-trainer.py; do
    cp "$final/shared/$file" "$root/shared/$file"
done
cp "$w20/shared/w20-trainer.py" "$runner/w20-trainer.py"
{
    sha256sum "$NANOCHAT_BASE_DIR"/chatsft_checkpoints/double-s*/{model_001416.pt,meta_001416.json}
    sha256sum "$NANOCHAT_BASE_DIR"/chatsft_checkpoints/t-s1/{model_000075.pt,meta_000075.json}
    sha256sum "$NANOCHAT_BASE_DIR"/tokenizer/{tokenizer.pkl,token_bytes.pt}
    sha256sum "$NANOCHAT_BASE_DIR"/data/sft/*/{manifest.json,train.jsonl,val.jsonl}
} > "$root/inputs.sha256"
sha256sum "$repo"/nanochat/{gpt,engine,tokenizer,inference,flash_attention}.py "$repo/solvers/default.py" \
    "$repo/scripts/chat_sft.py" "$root/shared/"*.py "$runner/"*.sh "$runner/"*.py > "$root/source.sha256"
"$python" "$runner/probe.py" cpu "$root/cpu-boundary.json"
"$python" "$runner/report.py" preflight "$root" "$final" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
