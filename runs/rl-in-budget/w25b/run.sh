#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
index=${SLURM_ARRAY_TASK_ID:?}
seeds=(1 2 42)
seed=${seeds[index % 3]}
if ((index < 3)); then
    group=short
    arms=(large-code large-mixed)
else
    group=full
    arms=(control)
fi
read -r parent_cap < <("$python" "$runner/study.py" cap "$root" "$group")
sha256sum --quiet -c "$root/inputs.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv
parent_tag=$group-parent-s$seed
tail_tag=$group-tail-s$seed
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent_tag"
train() {
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$parent/shared/trainer.py" "$parent/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}
evaluate() {
    "$python" -m scripts.evaluate --model "$1" --output "$root/results/$2.json" \
        --save-outputs "$root/results/$2.predictions.jsonl"
}
train --source base --model-tag d14 --model-step 4737 --output-tag "$parent_tag" \
    --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 \
    --stop-after "$parent_cap" --init-lr-frac 0.8 --save-every -1
train --source sft --model-tag "$parent_tag" --model-step "$parent_cap" --output-tag "$tail_tag" \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 25 \
    --init-lr-frac 0.4 --save-every 25 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
"$python" "$runner/study.py" start "$root" "$group" "$seed"
evaluate "sft:$tail_tag:25" "$group-s$seed-start"
for arm in "${arms[@]}"; do
    read -r math code interval < <("$python" "$runner/study.py" dose "$root" "$arm")
    tag=$arm-s$seed
    "$python" -m scripts.chat_rl --model-tag "$tail_tag" --model-step 25 --output-tag "$tag" \
        --math-tokens "$math" --code-tokens "$code" --save-every "$interval"
    "$python" "$runner/study.py" select "$root" "$arm" "$seed" > "$root/results/$tag.selection.tmp"
    mv -T "$root/results/$tag.selection.tmp" "$root/results/$tag.selection.tsv"
    while read -r label step; do
        evaluate "rl:$tag:$step" "$tag-$label"
    done < "$root/results/$tag.selection.tsv"
    touch "$root/results/$tag.complete"
done
