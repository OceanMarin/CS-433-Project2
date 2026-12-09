#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
seeds=(1 2 42)
arm=${1:?Expected study arm}
seed=${seeds[SLURM_ARRAY_TASK_ID]}
out=$root/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
test -e "$out/base.done"
mkdir -p "$out/results"
exec 9>"$out/sft-$seed.lock"
flock -n 9
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/results/gpu-s$seed.csv"
cat "$out/results/gpu-s$seed.csv"

parent=double-s$seed
tail=t-s$seed
parent_cap=$("$python" "$runner/verify.py" parent-cap "$root")
train() {
    local stage=$1
    shift
    local receipt=$out/results/strict-$stage-s$seed
    mkdir -p "$receipt"
    W27_RECEIPT_DIR=$receipt CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- \
        "$root/shared/strict-adapter.py" deterministic "$root/shared/trainer.py" -- "$root/shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --val-every -1 --run dummy "$@"
}

parent_dir=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent
if [[ ! -d $parent_dir ]]; then
    train parent --source base --model-tag "$arm" --model-step "$steps" --output-tag "$parent" \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 \
        --stop-after "$parent_cap" --init-lr-frac 0.8 --save-every -1
fi
parent_step=$("$python" "$runner/verify.py" parent-step "$root" "$arm" "$seed")
if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/meta_000100.json ]]; then
    train tail --source sft --model-tag "$parent" --model-step "$parent_step" --output-tag "$tail" \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi
for step in 50 75 100; do
    stem=$out/results/$tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:$tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/results/completed-$seed"
