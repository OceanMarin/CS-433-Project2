#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test ! -e "$root/prepared"
test -f "$scout/prepared"
mkdir -p "$NANOCHAT_BASE_DIR/data" "$NANOCHAT_BASE_DIR/chatsft_checkpoints" "$root/logs" "$root/results"
ln -sT "$scout/nanochat/data/rl" "$NANOCHAT_BASE_DIR/data/rl"
ln -sT "$parent/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
sources=(data/val/{math,code}_val.jsonl "$parent/nanochat/tokenizer/"{tokenizer.pkl,token_bytes.pt})
for seed in 1 2 42; do
    tag=t-s$seed
    source_dir=$parent/nanochat/chatsft_checkpoints/$tag
    target=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
    mkdir "$target"
    for step in 25 50 75; do
        for file in "model_0000$step.pt" "meta_0000$step.json"; do
            test -s "$source_dir/$file"
            sources+=("$source_dir/$file")
            ln -s "$source_dir/$file" "$target/$file"
        done
    done
    for step in 50 75; do
        sources+=("$parent/results/$tag-$step.json" "$parent/results/$tag-$step.predictions.jsonl")
    done
done
sources+=("$scout/nanochat/data/rl/"{tinygsm,mbpp}/{manifest.json,train.jsonl,val.jsonl})
sha256sum "${sources[@]}" > "$root/inputs.sha256"
"$python" "$runner/verify.py" prepare "$root" "$parent" > "$root/preflight.json"
touch "$root/prepared"
cat "$root/preflight.json"
