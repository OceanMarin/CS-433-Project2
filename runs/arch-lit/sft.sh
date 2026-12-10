#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
arm=$1
phase=${2:-initial}
case "$phase" in
    initial) seeds=(1 2 42) ;;
    extend) seeds=(3 4 5) ;;
    *) echo "Unknown SFT phase: $phase" >&2; exit 2 ;;
esac
seed=${seeds[SLURM_ARRAY_TASK_ID]}
out=$root/full/$arm
export NANOCHAT_BASE_DIR=$out/nanochat
test -e "$out/base.done"
mkdir -p "$out/results"
exec 9>"$out/sft-$seed.lock"
flock -n 9
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/results/gpu-s$seed.csv"
cat "$out/results/gpu-s$seed.csv"
steps=$("$python" "$runner/verify.py" step "$root" full "$arm")
parent=stacked-parent-s$seed
tail=stacked-tail-s$seed

train() {
    local stage=$1
    shift
    local receipt=$out/results/strict-$stage-s$seed
    mkdir -p "$receipt"
    W47_STRICT=1 W27_RECEIPT_DIR=$receipt CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- \
        "$runner/launch.py" "$arm" path \
        "$shared/trainer.py" "$shared/w5-trainer.py" --seed "$seed" --load-optimizer 0 \
        --val-every -1 --run=dummy "$@"
}

if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent/meta_001416.json ]]; then
    train parent --source base --model-tag "$arm" --model-step "$steps" --output-tag "$parent" \
        --max-seq-len 256 --device-batch-size 24 --batch-size 384 \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 1416 \
        --stop-after 1416 --init-lr-frac 0.8 --save-every -1
fi
"$python" "$runner/verify.py" sft "$root" "$arm" "$seed" parent > /dev/null

if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/meta_000075.json ]]; then
    train tail --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 75 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi
for step in 25 75; do
    stem=$out/results/$tail-$step
    "$python" "$runner/verify.py" sft "$root" "$arm" "$seed" "$step" > "$stem.ledger.json"
    "$python" "$runner/launch.py" "$arm" path "$shared/w5-capture.py" --model "sft:$tail:$step" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/results/completed-$seed"
