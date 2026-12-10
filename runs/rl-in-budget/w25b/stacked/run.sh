#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$root/prepared"
arm=${1:?arm}
seed=${2:?seed}
tag=$arm-s$seed
source_tag=$arm-tail-s$seed
source_dir=$w28b/nanochat/chatsft_checkpoints/$tag
test -f "$w28b/results/$tag.tail25-ready"
sha256sum --quiet -c "$root/inputs.sha256"
target=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$source_tag
mkdir "$target"
for file in model_000025.pt meta_000025.json; do
    test -s "$source_dir/$file"
    ln -s "$source_dir/$file" "$target/$file"
done
sha256sum "$target/"{model_000025.pt,meta_000025.json} > "$root/results/$tag.input.sha256"
"$python" "$runner/stacked.py" plan "$root" "$w28b" "$part1" "$arm" "$seed" > "$root/results/$tag.plan.json"
cat "$root/results/$tag.plan.json"
read -r dose interval < <("$python" "$runner/stacked.py" params "$root" "$w28b" "$part1" "$arm" "$seed")
nvidia-smi --query-gpu=name,driver_version --format=csv
evaluate() {
    "$python" -m scripts.evaluate --model "$1" --output "$root/results/$2.json" \
        --save-outputs "$root/results/$2.predictions.jsonl"
}
evaluate "sft:$source_tag:25" "$tag-start"
"$python" -m scripts.chat_rl --model-tag "$source_tag" --model-step 25 --output-tag "$tag" \
    --math-tokens 0 --code-tokens "$dose" --save-every "$interval"
"$python" "$runner/stacked.py" select "$root" "$w28b" "$part1" "$arm" "$seed" > "$root/results/$tag.selection.tmp"
mv -T "$root/results/$tag.selection.tmp" "$root/results/$tag.selection.tsv"
while read -r label step; do
    evaluate "rl:$tag:$step" "$tag-$label"
done < "$root/results/$tag.selection.tsv"
touch "$root/results/$tag.complete"
