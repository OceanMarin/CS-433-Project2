#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$NANOCHAT_BASE_DIR/chatsft_checkpoints" "$root/results"
tinygsm_cache="$(dirname "$repo")/nanochat/task_data/TinyGSM--TinyGSM/00000.parquet"
test -s "$tinygsm_cache"
mkdir -p "$NANOCHAT_BASE_DIR/task_data/TinyGSM--TinyGSM"
ln -s "$tinygsm_cache" "$NANOCHAT_BASE_DIR/task_data/TinyGSM--TinyGSM/00000.parquet"
test -s "$parent/nanochat/tokenizer/tokenizer.pkl"
ln -sT "$parent/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
for seed in 1 2 42; do
    tag=t-s$seed
    source_dir=$parent/nanochat/chatsft_checkpoints/$tag
    target=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
    mkdir "$target"
    for file in model_000075.pt meta_000075.json; do
        test -s "$source_dir/$file"
        ln -s "$source_dir/$file" "$target/$file"
    done
done
sha256sum "$NANOCHAT_BASE_DIR/chatsft_checkpoints"/t-s*/{model_000075.pt,meta_000075.json} > "$root/parents.sha256"
"$python" -m scripts.prepare_data --rl
touch "$root/prepared"
