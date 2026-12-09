#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
seeds=(1 2 42)
arms=(c m g s)
index=$SLURM_ARRAY_TASK_ID
arm=${arms[index % 4]}
seed=${seeds[index / 4]}
parent=double-s$seed
tail=$arm-s$seed
read -r mix extra < <("$python" "$runner/report.py" parameters "$root" "$arm")
geometry=(--max-seq-len 192 --device-batch-size 32 --batch-size 512)
[[ $arm != s ]] || geometry=(--max-seq-len 256 --device-batch-size 24 --batch-size 384)
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv
test ! -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail"
W20_RECEIPT=$root/selection/$tail.json "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- \
    "$root/shared/trainer.py" "$root/shared/w20-trainer.py" \
    --seed "$seed" $extra --load-optimizer 0 "${geometry[@]}" --val-every -1 --run dummy \
    --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
    --mixture "$mix" --num-iterations 150 --stop-after 100 \
    --init-lr-frac 0.4 --save-every 25 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
for step in 50 75 100; do
    stem=$root/results/$tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:$tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
