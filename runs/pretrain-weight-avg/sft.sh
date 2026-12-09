#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/source.sha256"
seeds=(1 2 42)
selected=$("$python" "$runner/verify.py" selected "$root")
arms=(raw "$selected")
index=${SLURM_ARRAY_TASK_ID:?}
arm=${arms[index / 3]}
seed=${seeds[index % 3]}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$out/results" "$NANOCHAT_BASE_DIR/base_checkpoints"
exec 9>"$out/sft-$seed.lock"
flock -n 9
link_read_only_input "$root/pretrain/nanochat/base_checkpoints/$arm" "$NANOCHAT_BASE_DIR/base_checkpoints/$arm"
for item in data tokenizer; do
    link_read_only_input "$corpus/$item" "$NANOCHAT_BASE_DIR/$item"
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

parent=double-s$seed
tail=t-s$seed
parent_cap=1416
train() {
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}

parent_dir=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent
if [[ ! -s $parent_dir/meta_001416.json ]]; then
    train --source base --model-tag "$arm" --model-step "$steps" --output-tag "$parent" \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 \
        --stop-after "$parent_cap" --init-lr-frac 0.8 --save-every -1
fi
parent_step=$("$python" "$runner/verify.py" parent-step "$root" "$arm" "$seed")
if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/meta_000100.json ]]; then
    train --source sft --model-tag "$parent" --model-step "$parent_step" --output-tag "$tail" \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi
for step in 50 75 100; do
    stem=$out/results/$tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:$tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/results/completed-$seed"
