#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$root/prepared"
seed=${1:?SFT seed required}
tail_step=${2:?tail step required}
tag=t-s$seed
dose=$("$python" "$runner/verify.py" dose "$tail_step")
export NANOCHAT_BASE_DIR=$root/arms/t$tail_step/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
for folder in chatsft_checkpoints data tokenizer; do
    ln -sT "$root/nanochat/$folder" "$NANOCHAT_BASE_DIR/$folder" 2>/dev/null ||
        test "$(readlink "$NANOCHAT_BASE_DIR/$folder")" = "$root/nanochat/$folder"
done
sha256sum --quiet -c "$root/inputs.sha256"
test ! -e "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag"
nvidia-smi --query-gpu=name,driver_version --format=csv
prefix=$root/results/t$tail_step-s$seed
if [[ $tail_step == 25 ]]; then
    "$python" -m scripts.evaluate --model "sft:$tag:$tail_step" \
        --output "$prefix-start.json" --save-outputs "$prefix-start.predictions.jsonl"
fi
"$python" -m scripts.chat_rl --model-tag "$tag" --model-step "$tail_step" \
    --math-tokens 0 --code-tokens "$dose" --save-every 25
"$python" "$runner/verify.py" select "$root" "$tail_step" "$seed" > "$prefix.selection.tmp"
mv -T "$prefix.selection.tmp" "$prefix.selection.tsv"
while read -r label step; do
    stem=$prefix-$label
    "$python" -m scripts.evaluate --model "rl:$tag:$step" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl"
done < "$prefix.selection.tsv"
touch "$prefix.complete"
