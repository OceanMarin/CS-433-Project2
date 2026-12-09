#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
depth=$1
out=$root/$depth
export NANOCHAT_BASE_DIR=$out/nanochat
seeds=(1 2 42)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
parent=double-s$seed
tail=B-s$seed
parent_mix=gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1
tail_mix=gsm8k:16,mbpp:8,tinygsm:0.125
read -r base_step parent_cap < <("$python" -c 'import json, sys; p=json.load(open(sys.argv[1])); print(p["base_step"], p["parent_stop_cap"])' "$out/preflight.json")
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv

train() {
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}

evaluate() {
    local checkpoint=$1 label=$2
    if [[ -s $out/results/$label.json && -s $out/results/$label.predictions.jsonl && -s $out/results/$label.calls.json ]]; then
        return
    fi
    "$python" "$root/shared/w5-capture.py" --model "$checkpoint" --output "$out/results/$label.json" \
        --save-outputs "$out/results/$label.predictions.jsonl" --diagnostics "$out/results/$label.calls.json"
}

parent_dir=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent
if [[ ! -d $parent_dir ]]; then
    train --source base --model-tag "$depth" --model-step "$base_step" --output-tag "$parent" \
        --mixture "$parent_mix" --num-iterations 2220 --stop-after "$parent_cap" --save-every -1
fi
parent_step=$("$python" "$runner/report.py" parent-step "$root" "$depth" "$seed")
evaluate "sft:$parent:$parent_step" "$parent"

tail_dir=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail
if [[ ! -d $tail_dir ]]; then
    train --source sft --model-tag "$parent" --model-step "$parent_step" --output-tag "$tail" \
        --mixture "$tail_mix" --num-iterations 150 --stop-after 100 --save-every 25 \
        --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi
test -s "$tail_dir/meta_000100.json"
for step in 50 75 100; do
    evaluate "sft:$tail:$step" "$tail-$step"
done
