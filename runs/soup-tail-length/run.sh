#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"

slot=${SLURM_ARRAY_TASK_ID:?}
read -r tag arm rep p1 p2 t1 t2 P horizon L tail_horizon < <(
    "$python" "$runner/study.py" parameters "$root" "$slot"
)
out=$root/runs/$tag
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test ! -e "$out/done"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
test "$(cat "$out/gpu.txt")" = 'NVIDIA L40S, 46068 MiB, 560.35.03'
echo "W59 slot=$slot tag=$tag arm=$arm rep=$rep parents=($p1,$p2) tails=($t1,$t2) P=$P horizon=$horizon L=$L tail_horizon=$tail_horizon"

export NANOCHAT_BASE_DIR=$out/nanochat W38_ROOT=$root W38_PARENT_SEQUENCE=512
mkdir -p "$NANOCHAT_BASE_DIR"
for item in tokenizer data base_checkpoints; do
    ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
done

train() {
    local stage=$1 wrap=$2 seed=$3
    shift 3
    export W27_RECEIPT_DIR=$out/$stage
    mkdir "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$root/shared/$wrap" --seed "$seed" --load-optimizer 0 \
        --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
}

evaluate() {
    local model=$1 stem=$2
    "$python" "$root/shared/w5-capture.py" --model "$model" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
}

parent_seeds=("$p1" "$p2")
tail_seeds=("$t1" "$t2")
for idx in 0 1; do
    n=$((idx + 1))
    train "parent$n" parent_rows.py "${parent_seeds[$idx]}" \
        --source base --model-tag w2 --model-step 4737 --output-tag "parent$n" \
        --max-seq-len 512 --device-batch-size 12 --batch-size 192 \
        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations "$horizon" --stop-after "$P" \
        --init-lr-frac 0.8 --save-every -1
    train "tail$n" w5-trainer.py "${tail_seeds[$idx]}" \
        --source sft --model-tag "parent$n" --model-step "$P" --output-tag "tail$n" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations "$tail_horizon" --stop-after "$L" --save-every "$L" \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
    evaluate "sft:tail$n:$L" "$out/tail$n"
done

"$python" "$runner/study.py" build "$root" "$slot"
evaluate "sft:$tag:0" "$out/soup"
"$python" "$runner/study.py" publish "$root" "$slot"
touch "$out/done"
