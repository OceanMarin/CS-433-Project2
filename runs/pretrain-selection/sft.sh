#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

index=$SLURM_ARRAY_TASK_ID
arm=${arms[index / 3]}
seeds=(1 2 42)
seed=${seeds[index % 3]}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
test -s "$out/base.json"
mkdir -p "$out/results"
exec 9>"$out/sft-$seed.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv

parent=double-s$seed
tail=B-s$seed
common=(--seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512
        --val-every -1 --run dummy)
"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/seeded_sft.py" \
    "${common[@]}" \
    --source base --model-tag "$arm" --model-step 6977 --output-tag "$parent" \
    --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 --stop-after 1742 --save-every 146 \
    --init-lr-frac 0.8 --warmdown-ratio 0.5 --final-lr-frac 0
"$python" "$runner/verify.py" parent "$root" "$arm" "$seed"

"$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/w5-trainer.py" \
    "${common[@]}" --source sft --model-tag "$parent" --model-step 1742 --output-tag "$tail" \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 \
    --save-every 25 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
data_flops=$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["data_flops"])' \
    "$corpus/data/fineweb_selection_$arm/manifest.json")
for step in 75 100; do
    "$python" "$runner/verify.py" tail "$root" "$arm" "$seed" "$step"
    stem=$out/results/$tail-$step
    "$python" -m scripts.evaluate --model "sft:$tail:$step" --data-flops "$data_flops" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl"
done
