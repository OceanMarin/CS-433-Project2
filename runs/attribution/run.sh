#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
recipe=${1:?}
index=${SLURM_ARRAY_TASK_ID:?}
seeds=(1 2 42)
seed=${seeds[index / 2]}
base=${bases[index % 2]}
base_tag=$base
[[ $base != w2 ]] || base_tag=d14
export NANOCHAT_BASE_DIR=$root/$base/nanochat
stem=$root/results/$base-$recipe-s$seed
exec 9>"$stem.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum --quiet -c "$w25/runner/frozen.sha256"
awk '$2 ~ /\/shared\/|\/scripts\/chat_sft\.py$/ {print}' "$final/source.sha256" | sha256sum --quiet -c -
# Check the exact weight this task loads and all small frozen inputs.
awk -v recipe="$recipe" -v nano="$NANOCHAT_BASE_DIR/" -v seed="$seed" '
    $2 ~ /\/model_004737.pt$/ {if (recipe != "original" && index($2, nano) == 1) print; next}
    $2 ~ /\/model_000025.pt$/ {if (recipe == "original" && index($2, nano) == 1 && $2 ~ "/t-s" seed "/") print; next}
    {print}
' "$root/inputs.sha256" | sha256sum --quiet -c -
nvidia-smi --query-gpu=name,driver_version --format=csv
echo "W32 base=$base recipe=$recipe seed=$seed"
tail=t-s$seed
tail_cap=75
[[ $pair != w21 ]] || tail_cap=25
if [[ $recipe != original ]]; then
    read -r horizon seq micro batch < <("$python" "$runner/verify.py" geometry "$recipe")
    parent=$recipe-parent-s$seed
    tail=$recipe-tail-s$seed
    test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent"
    train() {
        "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$final/shared/trainer.py" "$final/shared/w5-trainer.py" \
            --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy "$@"
    }
    train --source base --model-tag "$base_tag" --model-step 4737 --output-tag "$parent" \
        --max-seq-len "$seq" --device-batch-size "$micro" --batch-size "$batch" \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations "$horizon" \
        --stop-after 1416 --init-lr-frac 0.8 --save-every -1
    train --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after "$tail_cap" --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi
evaluate() {
    "$python" -m scripts.evaluate --model "$1" --output "$2.json" --save-outputs "$2.predictions.jsonl"
}
"$python" "$runner/verify.py" start "$root" "$base" "$recipe" "$seed"
evaluate "sft:$tail:25" "$stem-t25"
if [[ $recipe != original && $tail_cap == 75 ]]; then
    evaluate "sft:$tail:75" "$stem-t75"
fi
test ! -e "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tail"
"$python" -m scripts.chat_rl --model-tag "$tail" --model-step 25 --math-tokens 0 \
    --code-tokens 5000000 --save-every 25
"$python" "$runner/verify.py" finish "$root" "$base" "$recipe" "$seed" > "$stem.rl.tmp"
mv -T "$stem.rl.tmp" "$stem.rl.json"
while read -r label step; do
    evaluate "rl:$tail:$step" "$stem-$label"
done < <("$python" "$runner/verify.py" endpoints "$stem.rl.json")
touch "$stem.done"
