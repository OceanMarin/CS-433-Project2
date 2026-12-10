#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
mode=${1:?Pass fresh or reuse}
read -r arm seed seq micro batch horizon origin < <(
    "$python" "$runner/report.py" parameters "$root" "$mode" "$SLURM_ARRAY_TASK_ID"
)
label=$arm-s$seed
out=$root/runs/$label
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test ! -e "$out/done"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader |
    tee "$out/gpu.txt"
test "$(cat "$out/gpu.txt")" = "NVIDIA L40S, 46068 MiB, 560.35.03"
echo "W42 $mode arm=$arm seed=$seed parent_sequence=$seq parent_horizon=$horizon"
export NANOCHAT_BASE_DIR=$out/nanochat W38_ROOT=$root W38_PARENT_SEQUENCE=$seq
train() {
    local stage=$1 wrapper=$2
    shift 2
    export W27_RECEIPT_DIR=$out/$stage
    mkdir -p "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$wrapper" --seed "$seed" --load-optimizer 0 \
        --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
}

if [[ $mode == fresh ]]; then
    mkdir "$NANOCHAT_BASE_DIR"
    for item in tokenizer data base_checkpoints; do
        ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
    done
    wrapper=$root/shared/w5-trainer.py
    if [[ $arm == stack512 ]]; then wrapper=$root/shared/parent_rows.py; fi
    train parent "$wrapper" --source base --model-tag w2 --model-step 4737 \
        --output-tag parent --max-seq-len "$seq" --device-batch-size "$micro" --batch-size "$batch" \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations "$horizon" \
        --stop-after 1416 --init-lr-frac 0.8 --save-every -1
    train tail "$root/shared/w5-trainer.py" --source sft --model-tag parent --model-step 1416 \
        --output-tag tail --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
    steps=(25 50 75 100)
else
    # Give the frozen evaluator a local working layout with archived weights read-only.
    mkdir "$NANOCHAT_BASE_DIR"
    for item in tokenizer chatsft_checkpoints; do
        ln -sT "$origin/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
    done
    steps=(25)
fi

"$python" "$runner/report.py" verify "$root" "$arm" "$seed"
for step in "${steps[@]}"; do
    stem=$out/tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
"$python" "$runner/report.py" archive "$root" "$arm" "$seed" "$archive"
touch "$out/done"
