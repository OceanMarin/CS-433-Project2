#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/sft_setup.sh"
phase=${1:?Pass screen, extend, or gate}

if [[ $phase == gate ]]; then
    sha256sum --quiet -c "$root/source.sha256"
    if "$python" "$runner/sft_report.py" gate "$root"; then
        exit 0
    fi
    if command -v scancel >/dev/null 2>&1 && [[ -s $root/sft-extend-job-id ]]; then
        scancel "$(cat "$root/sft-extend-job-id")" && exit 0
    fi
    exit 1
fi

read -r arm seed < <("$python" "$runner/sft_report.py" parameters "$phase" "$SLURM_ARRAY_TASK_ID")
out=$root/runs/$arm-s$seed
mkdir -p "$out/nanochat" "$out/results"
export NANOCHAT_BASE_DIR=$out/nanochat
exec 9>"$out/sft.lock"
flock -n 9
test ! -e "$out/results/completed"

sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/base-weights.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
echo "W35 stacked SFT phase=$phase arm=$arm seed=$seed"

for item in data tokenizer; do
    ln -sT "$corpus/$item" "$NANOCHAT_BASE_DIR/$item" 2>/dev/null ||
        test "$(readlink "$NANOCHAT_BASE_DIR/$item")" = "$corpus/$item"
done
mkdir -p "$NANOCHAT_BASE_DIR/base_checkpoints"
ln -sT "$bases_root/full/$arm/nanochat/base_checkpoints/$arm" "$NANOCHAT_BASE_DIR/base_checkpoints/$arm" 2>/dev/null ||
    test "$(readlink "$NANOCHAT_BASE_DIR/base_checkpoints/$arm")" = "$bases_root/full/$arm/nanochat/base_checkpoints/$arm"

parent=stacked-parent-s$seed
tail=stacked-tail-s$seed

train() {
    local stage=$1
    shift
    export W27_RECEIPT_DIR=$out/strict-$stage
    mkdir -p "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$runner/launch.py" "$arm" path \
        "$shared/adapter.py" deterministic "$shared/trainer.py" -- "$shared/w5-trainer.py" \
        --seed "$seed" --load-optimizer 0 --val-every -1 --run=dummy "$@" 2>&1 | tee "$out/$stage.log"
}

if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent/meta_001416.json ]]; then
    train parent --source base --model-tag "$arm" --model-step 4737 --output-tag "$parent" \
        --max-seq-len 256 --device-batch-size 24 --batch-size 384 \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 \
        --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --save-every -1
fi

if [[ ! -s $NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/meta_000075.json ]]; then
    train tail --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 \
        --num-iterations 150 --stop-after 75 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
fi

for step in 25 75; do
    stem=$out/results/$tail-$step
    "$python" "$runner/sft_report.py" verify "$root" "$arm" "$seed" "$step" > "$stem.ledger.json"
    "$python" "$runner/launch.py" "$arm" path "$shared/w5-capture.py" --model "sft:$tail:$step" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/results/completed"
