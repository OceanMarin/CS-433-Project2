#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/shared" "$root/logs" "$root/results" "$root/selection" "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints,data/sft}
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"
link() {
    local name=$1 target=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}
link "$NANOCHAT_BASE_DIR/tokenizer" "$control/nanochat/tokenizer"
for name in gsm8k mbpp tinygsm; do
    link "$NANOCHAT_BASE_DIR/data/sft/$name" "$control/nanochat/data/sft/$name"
done
for seed in 1 2 42; do
    link "$NANOCHAT_BASE_DIR/chatsft_checkpoints/double-s$seed" "$control/nanochat/chatsft_checkpoints/double-s$seed"
done
sha256sum -c "$combo/trainer.sha256"
for f in trainer.py combo_reference.py w5-capture.py w5-trainer.py; do
    cp "$final/shared/$f" "$root/shared/$f"
done
cp "$runner/w20-trainer.py" "$root/shared/w20-trainer.py"
sha256sum "$repo/scripts/chat_sft.py" "$root/shared/"*.py "$runner/"*.sh "$runner/report.py" > "$root/source.sha256"
"$python" "$runner/report.py" preflight "$root" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
