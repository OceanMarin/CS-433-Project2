#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"
test -s "$root/selection-census.json"
test -s "$root/other-census.json"
sha256sum -c "$final/source.sha256"
sha256sum -c "$w20/source.sha256"
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
for f in trainer.py combo_reference.py w5-capture.py; do
    cp "$final/shared/$f" "$root/shared/$f"
done
cp "$w20/shared/w20-trainer.py" "$root/shared/w20_trainer.py"
cp "$w20/runner/report.py" "$root/shared/w20_report.py"
cmp "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" "$marin/nanochat/tokenizer/tokenizer.pkl"
cmp "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" "$marin/nanochat/tokenizer/token_bytes.pt"
sha256sum "$repo/scripts/chat_sft.py" "$root/shared/"*.py "$runner/"*.sh "$runner/"*.py \
    "$runner/data.json" "$root/selection-census.json" "$root/other-census.json" \
    "$NANOCHAT_BASE_DIR/tokenizer/"{tokenizer.pkl,token_bytes.pt} > "$root/source.sha256"
sha256sum "$NANOCHAT_BASE_DIR/chatsft_checkpoints/"double-s{1,2,42}/{model,meta}_001416.* > "$root/parents.sha256"
"$python" "$runner/report.py" preflight "$root" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"
sha256sum "$root/preflight.json" >> "$root/source.sha256"
