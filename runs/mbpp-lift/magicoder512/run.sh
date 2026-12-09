#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
read -r dose seed mix < <("$python" "$runner/magicoder_report.py" parameters "$root" "$control" "$SLURM_ARRAY_TASK_ID")
out=$root/runs/$dose-s$seed
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir "$NANOCHAT_BASE_DIR"
for name in tokenizer data base_checkpoints; do
    ln -sT "$root/nanochat/$name" "$NANOCHAT_BASE_DIR/$name"
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "W37 Magicoder 512 $dose seed=$seed parent=$mix control=$(cat "$control/w2.job-id")"

train() {
    local stage=$1 wrapper=$2
    shift 2
    export W27_RECEIPT_DIR=$out/$stage
    mkdir "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$w38_runner/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$wrapper" --seed "$seed" --load-optimizer 0 \
        --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
}

train parent "$w38_runner/parent_rows.py" --source base --model-tag w2 --model-step 4737 \
    --output-tag parent --max-seq-len 512 --device-batch-size 12 --batch-size 192 \
    --mixture "$mix" --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --save-every -1
test -s "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent/meta_001416.json"
train tail "$root/shared/w5-trainer.py" --source sft --model-tag parent --model-step 1416 \
    --output-tag tail --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
    --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
for step in 50 75 100; do
    stem=$out/tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/done"
