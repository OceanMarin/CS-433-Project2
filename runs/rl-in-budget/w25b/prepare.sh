#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test ! -e "$root/preflight.json"
test -e "$scout/prepared"
mkdir -p "$NANOCHAT_BASE_DIR"/{base_checkpoints,data} "$root"/{logs,results}
ln -sT "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/d14"
ln -sT "$parent/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sT "$parent/nanochat/data/sft" "$NANOCHAT_BASE_DIR/data/sft"
ln -sT "$scout/nanochat/data/rl" "$NANOCHAT_BASE_DIR/data/rl"
sha256sum "$base/meta_004737.json" "$NANOCHAT_BASE_DIR/tokenizer/"{tokenizer.pkl,token_bytes.pt} \
    "$NANOCHAT_BASE_DIR/data/sft/"{gsm8k,mbpp,tinygsm,metamathqa}/{manifest.json,train.jsonl,val.jsonl} \
    "$NANOCHAT_BASE_DIR/data/rl/"{gsm8k,tinygsm,mbpp}/{manifest.json,train.jsonl,val.jsonl} > "$root/inputs.sha256"
"$python" "$runner/study.py" preflight "$root" "$parent" > "$root/preflight.tmp"
mv -T "$root/preflight.tmp" "$root/preflight.json"
cat "$root/preflight.json"
