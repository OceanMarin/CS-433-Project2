#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{logs,results} "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints}
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/source.sha256"
sha256sum -c "$w2/source.sha256"
test "$(git -C "$cold/repo" rev-parse HEAD)" = d7ad205332302038d7e8affea086408a829e0bb3
git -C "$cold/repo" show HEAD:scripts/chat_sft.py | cmp - "$cold/repo/scripts/chat_sft.py"
ln -sT "$w2/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sT "$w2/nanochat/data" "$NANOCHAT_BASE_DIR/data"
ln -sT "$scratch/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14" "$NANOCHAT_BASE_DIR/base_checkpoints/d14"
files=("$runner/"*.py "$runner/"*.sh "$w2/shared/w5-capture.py" "$cold/repo/scripts/chat_sft.py"
       "$NANOCHAT_BASE_DIR/tokenizer/"{tokenizer.pkl,token_bytes.pt}
       "$NANOCHAT_BASE_DIR/base_checkpoints/d14/"{meta_004737.json,model_004737.pt}
       "$repo/"{uv.lock,data/val/math_val.jsonl,data/val/code_val.jsonl})
for dataset in gsm8k mbpp tinygsm metamathqa; do
    directory=$NANOCHAT_BASE_DIR/data/sft/$dataset
    files+=("$directory/"*.json "$directory/"*.jsonl)
done
for cohort in w2 s123 cold; do
    for seed in 1 2 42; do
        directory=$(tail_dir "$cohort" "$seed")
        "$python" "$runner/average.py" --check "$directory"
        files+=("$directory/"meta_000{050,075,100}.json)
    done
done
sha256sum "${files[@]}" > "$root/source.sha256.tmp"
mv "$root/source.sha256.tmp" "$root/source.sha256"
