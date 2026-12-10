#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

mkdir -p "$root"/{shared,logs,runs,results} "$NANOCHAT_BASE_DIR/data" "$archive"
exec 8>"$root/preflight.lock"
flock -n 8
test ! -e "$root/prepared"

# Verify archive and scratch root share the same filesystem for hard links.
test "$(stat -c %d "$root")" = "$(stat -c %d "$(dirname "$archive")")"

# Reuse read-only shared helpers from W38.
for file in adapter.py; do
    cp "$w38_orig/runner/$file" "$root/shared/$file"
done
for file in trainer.py w5-trainer.py; do
    cp "$w38_orig/shared/$file" "$root/shared/$file"
done

# Link fixed tokenizer, SFT data, and RL data read-only.
ln -sT "$w38_orig/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sT "$w38_orig/nanochat/data/sft" "$NANOCHAT_BASE_DIR/data/sft"
ln -sT "$w25/nanochat/data/rl" "$NANOCHAT_BASE_DIR/data/rl"

# Verify protected course files and reused inputs.
sources=(
    "$repo/scripts/chat_rl.py"
    "$repo/scripts/chat_sft.py"
    "$repo/scripts/evaluate.py"
    "$repo/scripts/plan_budget.py"
    "$repo/nanochat/rl.py"
    "$repo/nanochat/rl_exclude.json"
    "$repo/nanochat/gpt.py"
    "$repo/nanochat/compute.py"
    "$repo/nanochat/engine.py"
    "$repo/nanochat/optim.py"
    "$repo/tasks/eval_suite.py"
    "$repo/data/val/math_val.jsonl"
    "$repo/data/val/code_val.jsonl"
    "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"
    "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/rl/gsm8k/val.jsonl"
    "$NANOCHAT_BASE_DIR/data/rl/mbpp/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/mbpp/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/rl/mbpp/val.jsonl"
    "$NANOCHAT_BASE_DIR/data/rl/tinygsm/manifest.json"
    "$NANOCHAT_BASE_DIR/data/rl/tinygsm/train.jsonl"
    "$NANOCHAT_BASE_DIR/data/rl/tinygsm/val.jsonl"
)
for name in gsm8k mbpp tinygsm; do
    sources+=(
        "$NANOCHAT_BASE_DIR/data/sft/$name/manifest.json"
        "$NANOCHAT_BASE_DIR/data/sft/$name/train.jsonl"
        "$NANOCHAT_BASE_DIR/data/sft/$name/val.jsonl"
    )
done
for seed in 1 2 42; do
    for pdir in \
        "$w38_orig/runs/w2-stack512-s$seed/nanochat/chatsft_checkpoints/parent" \
        "$w38_supp/runs/s123-stack512-short-s$seed/nanochat/chatsft_checkpoints/parent"; do
        sources+=("$pdir/model_001416.pt" "$pdir/meta_001416.json" "$pdir/optim_001416_rank0.pt")
    done
done

sha256sum "${sources[@]}" > "$root/inputs.sha256"
"$python" "$runner/verify.py" preflight "$root" > "$root/preflight.tmp"
mv "$root/preflight.tmp" "$root/preflight.json"

sha256sum "$runner/"*.sh "$runner/"*.py "$root/shared/"*.py "$root/preflight.json" "$root/inputs.sha256" > "$root/source.sha256"
touch "$root/prepared"
echo "W54 preflight OK: $root/preflight.json"
