#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mode=$1
seeds=(1 2 42)
arms=(p m t)
index=$SLURM_ARRAY_TASK_ID
seed=${seeds[index % 3]}
if [[ $mode == singles ]]; then
    arm=${arms[index / 3]}
else
    arm=$(cat "$root/combined-arm")
fi
read -r base_tag base_step parent_cap parent_mix tail_mix < <( \
    "$python" "$runner/report.py" parameters "$root" "$arm")
parent_lr=0.8
tail_lr=0.8
[[ $arm != *p* ]] || parent_lr=0.4
[[ $arm != *t* ]] || tail_lr=0.4
case "$arm" in
    t) parent=double-s$seed ;;
    p|pt) parent=p-parent-s$seed ;;
    m|mt) parent=m-parent-s$seed ;;
    pm|pmt) parent=pm-parent-s$seed ;;
    *) exit 2 ;;
esac
tail=$arm-s$seed
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv

train() {
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}

evaluate() {
    local model=$1 stem=$root/results/$2
    "$python" "$root/shared/w5-capture.py" --model "$model" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
}

parent_dir=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent
if [[ ! -d $parent_dir ]]; then
    train --source base --model-tag "$base_tag" --model-step "$base_step" --output-tag "$parent" \
        --mixture "$parent_mix" --num-iterations 2220 --stop-after "$parent_cap" \
        --init-lr-frac "$parent_lr" --save-every -1
fi
parent_step=$("$python" "$runner/report.py" parent-step "$root" "$arm" "$seed")
if [[ $arm == p || $arm == m || $arm == pm || $arm == pmt ]]; then
    evaluate "sft:$parent:$parent_step" "$parent"
fi
test ! -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail"
train --source sft --model-tag "$parent" --model-step "$parent_step" --output-tag "$tail" \
    --mixture "$tail_mix" --num-iterations 150 --stop-after 100 \
    --init-lr-frac "$tail_lr" --save-every 25 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
for step in 50 75 100; do
    evaluate "sft:$tail:$step" "$tail-$step"
done
