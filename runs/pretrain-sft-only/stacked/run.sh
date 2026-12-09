#!/usr/bin/env bash
set -euo pipefail
stacked=$(cd "$(dirname "$0")" && pwd)
source "$stacked/../runner/setup.sh"
source "$stacked/recipe.sh"
arm=${1:?Expected study arm}
seeds=(1 2 42)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
out=$stacked/$arm
results=$out/results
export NANOCHAT_BASE_DIR=$root/$arm/nanochat
test -f "$root/$arm/base.done"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$stacked/source.sha256"
mkdir -p "$results"
exec 9>"$out/sft-$seed.lock"
flock -n 9
nvidia-smi --query-gpu=name,driver_version --format=csv > "$results/gpu-s$seed.csv"
cat "$results/gpu-s$seed.csv"

parent=stacked-parent-s$seed
tail=stacked-tail-s$seed
train() {
    local stage=$1
    shift
    local receipt=$results/strict-$stage-s$seed
    mkdir -p "$receipt"
    W27_RECEIPT_DIR=$receipt CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- \
        "$root/shared/strict-adapter.py" deterministic "$root/shared/trainer.py" -- "$root/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy "$@"
}

parent_meta=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent/meta_001416.json
if [[ ! -s $parent_meta ]]; then
    train parent --source base --model-tag "$arm" --model-step "$steps" --output-tag "$parent" \
        --mixture "$parent_mix" --num-iterations "$parent_updates" --stop-after "$parent_updates" \
        --max-seq-len "$parent_seq" --device-batch-size "$parent_micro" --batch-size "$parent_batch" \
        --init-lr-frac 0.8 --save-every -1
fi
"$python" "$stacked/readout.py" parent "$root" "$arm" "$seed"
if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/meta_000100.json ]]; then
    train tail --source sft --model-tag "$parent" --model-step "$parent_updates" --output-tag "$tail" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi
for step in 25 50 75 100; do
    stem=$results/$tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:$tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$results/completed-$seed"
