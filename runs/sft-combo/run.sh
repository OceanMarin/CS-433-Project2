#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
seeds=(1 2 42)
index=$SLURM_ARRAY_TASK_ID
seed=${seeds[index % 3]}
if ((index < 3)); then
    arm=A
    mixture=gsm8k:16,mbpp:8
else
    arm=B
    mixture=gsm8k:16,mbpp:8,tinygsm:0.125
fi
tag=$arm-s$seed
test -s "$root/preflight.json"
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag"
nvidia-smi --query-gpu=name,driver_version --format=csv
sha256sum -c "$root/trainer.sha256"
"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$runner/trainer.py" "$root/w5-trainer.py" \
    --seed "$seed" --source sft --model-tag "double-s$seed" --model-step 1742 --output-tag "$tag" \
    --mixture "$mixture" --load-optimizer 0 --num-iterations 150 --stop-after 100 \
    --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
    --val-every -1 --save-every 25 --run dummy

for step in 50 75 100; do
    out="$root/results/$tag-$step"
    "$python" "$root/w5-capture.py" --model "sft:$tag:$step" --output "$out.json" \
        --save-outputs "$out.predictions.jsonl" --diagnostics "$out.calls.json"
done
