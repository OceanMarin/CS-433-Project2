#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
seeds=(1 2 42)
index=$SLURM_ARRAY_TASK_ID
arm=${arms[index / 3]}
seed=${seeds[index % 3]}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
test -e "$out/base.done"
mkdir -p "$out/results"
exec 9>"$out/sft-$seed.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv

parent=double-s$seed
tail=t-s$seed
parent_cap=$("$python" "$runner/verify.py" parent-cap "$root")
train() {
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}

parent_dir=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent
if [[ ! -d $parent_dir ]]; then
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

# The last seed to finish can assemble the verified report without another Slurm job.
for completed_arm in "${arms[@]}"; do
    for completed_seed in "${seeds[@]}"; do
        [[ -e $root/$completed_arm/results/completed-$completed_seed ]] || exit 0
    done
done
[[ ! -s $root/results.md ]] || exit 0
temporary=$(mktemp "$root/results.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"$python" "$runner/report.py" "$root" > "$temporary"
mv "$temporary" "$root/results.md"
