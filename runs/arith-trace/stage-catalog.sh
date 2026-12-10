#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
transfer=/work/cs-433/team_test/bche/$(basename "$root")-transfer
mkdir -p "$transfer"
cd "$final/nanochat"
files=(tokenizer/tokenizer.pkl tokenizer/token_bytes.pt)
for source in gsm8k mbpp metamathqa tinygsm; do
    files+=("data/sft/$source/manifest.json" "data/sft/$source/train.jsonl" "data/sft/$source/val.jsonl")
done
sha256sum "${files[@]}" > "$transfer/catalog-files.sha256"
tar --dereference -cf - "${files[@]}" | gzip -1 > "$transfer/catalog.tar.gz.tmp"
mv "$transfer/catalog.tar.gz.tmp" "$transfer/catalog.tar.gz"
