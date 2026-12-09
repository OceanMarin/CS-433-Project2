#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{shared,logs,results,selection} "$NANOCHAT_BASE_DIR"/{chatsft_checkpoints,data/sft,task_data}
link() {
    local name=$1 target=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}
link "$NANOCHAT_BASE_DIR/tokenizer" "$control/nanochat/tokenizer"
for name in gsm8k mbpp tinygsm metamathqa; do
    link "$NANOCHAT_BASE_DIR/data/sft/$name" "$control/nanochat/data/sft/$name"
done
link "$NANOCHAT_BASE_DIR/data/sft/smoltalk" "/scratch/bche/cs433-baseline-a5c7c4a/nanochat/data/sft/smoltalk"
link "$NANOCHAT_BASE_DIR/task_data/ise-uiuc--Magicoder-OSS-Instruct-75K" \
    "/scratch/bche/cs433-sft-code-9796ab9/nanochat/task_data/ise-uiuc--Magicoder-OSS-Instruct-75K"
for seed in 1 2 42; do
    link "$NANOCHAT_BASE_DIR/chatsft_checkpoints/double-s$seed" "$control/nanochat/chatsft_checkpoints/double-s$seed"
done
"$python" -m scripts.prepare_data --config "$runner/data.json" --num-workers 2
