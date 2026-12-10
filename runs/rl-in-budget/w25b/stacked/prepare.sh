#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$NANOCHAT_BASE_DIR"/{data,chatsft_checkpoints} "$root"/{logs,results}
for file in tokenizer.pkl token_bytes.pt; do
    cmp "$parent/nanochat/tokenizer/$file" "$w28b/nanochat/tokenizer/$file"
done
ln -sT "$w28b/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sT "$scout/nanochat/data/rl" "$NANOCHAT_BASE_DIR/data/rl"
sha256sum "$NANOCHAT_BASE_DIR/tokenizer/"{tokenizer.pkl,token_bytes.pt} \
    "$NANOCHAT_BASE_DIR/data/rl/"{mbpp,tinygsm}/{manifest.json,train.jsonl,val.jsonl} > "$root/inputs.sha256"
"$python" "$runner/stacked.py" preflight "$root" "$w28b" "$part1"
touch "$root/prepared"
