#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
seeds=(1 2 42)
arms=(c parity boundary)
index=$SLURM_ARRAY_TASK_ID
arm=${arms[index % 3]}
seed=${seeds[index / 3]}
tail=$arm-s$seed
parent=double-s$seed
adapter=$runner/w20-trainer.py
[[ $arm != parity ]] || adapter=$runner/parity_trainer.py
[[ $arm != boundary ]] || adapter=$runner/boundary_trainer.py
exec 9>"$root/$tail.lock"
flock -n 9
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv
echo "W36 arm=$arm seed=$seed parent=$parent"
test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail"
W20_RECEIPT=$root/selection/$tail.json W36_SELECTION=$root/selection/$tail-parity.json \
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$adapter" \
    --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --val-every -1 --run dummy --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 \
    --init-lr-frac 0.4 --save-every 25 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
for step in 50 75 100; do
    stem=$root/results/$tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:$tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$root/results/$tail.done"
