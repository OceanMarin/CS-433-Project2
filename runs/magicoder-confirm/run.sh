#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
mode=${1:?Pass fresh or reuse}
read -r base arm seed mix origin < <(
    "$python" "$runner/report.py" parameters "$root" "$mode" "$SLURM_ARRAY_TASK_ID"
)
label=$arm-$base-s$seed
out=$root/runs/$label
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test ! -e "$out/done"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
test "$(cat "$out/gpu.txt")" = 'NVIDIA L40S, 46068 MiB, 560.35.03'
echo "W44 $mode base=$base arm=$arm seed=$seed mixture=$mix source=$origin"
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir "$NANOCHAT_BASE_DIR"

train() {
    local stage=$1 wrapper=$2
    shift 2
    export W27_RECEIPT_DIR=$out/$stage
    mkdir "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$root/shared/$wrapper" --seed "$seed" --load-optimizer 0 \
        --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
}

if [[ $mode == fresh ]]; then
    for item in tokenizer data base_checkpoints; do
        ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
    done
    train parent parent_rows.py --source base --model-tag "$base" --model-step 4737 \
        --output-tag parent --max-seq-len 512 --device-batch-size 12 --batch-size 192 \
        --mixture "$mix" --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --save-every -1
    train tail w5-trainer.py --source sft --model-tag parent --model-step 1416 \
        --output-tag tail --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
    steps=(25 50 75 100)
else
    for item in tokenizer chatsft_checkpoints; do
        ln -sT "$origin/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
    done
    steps=(25)
fi

"$python" "$runner/report.py" verify "$root" "$label"
for step in "${steps[@]}"; do
    stem=$out/tail-$step
    "$python" "$root/shared/w5-capture.py" --model "sft:tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
"$python" "$runner/report.py" archive "$root" "$label" "$archive"
touch "$out/done"
