#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
depth=$1
out=$root/$depth
export NANOCHAT_BASE_DIR=$out/nanochat
seeds=(1 2 42)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
exec 9>"$out/sft-$seed.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
test -e "$out/base.done"
read -r base_step parent_cap < <("$python" "$runner/report.py" sft-plan "$root" "$depth")
parent=double-s$seed
tail=B-s$seed
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv

train() {
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}

train --source base --model-tag "$depth" --model-step "$base_step" --output-tag "$parent" \
    --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 \
    --num-iterations 2220 --stop-after "$parent_cap" --save-every -1
parent_step=$("$python" "$runner/report.py" parent-step "$root" "$depth" "$seed")
train --source sft --model-tag "$parent" --model-step "$parent_step" --output-tag "$tail" \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
    --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
"$python" "$runner/report.py" tail "$root" "$depth" "$seed"
for step in 75 100; do
    stem=$out/results/$tail-$step
    "$python" -m scripts.evaluate --model "sft:$tail:$step" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl"
done
