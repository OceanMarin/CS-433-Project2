#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
base=${1:?Pass s123 or w2}
seeds=(3 4 5 1 2 42)
seed=${seeds[SLURM_ARRAY_TASK_ID]}
out=$root/runs/$base-s$seed
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test ! -e "$out/done"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
test "$(cat "$out/gpu.txt")" = 'NVIDIA L40S, 46068 MiB, 560.35.03'
source_dir=$("$python" "$runner/study.py" source "$root" "$base" "$seed")
echo "W50b base=$base seed=$seed source=$source_dir"
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
for item in tokenizer data; do
    ln -sT "$source_dir/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
done
ln -sT "$source_dir/nanochat/chatsft_checkpoints/parent" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent"
first=1 counts=(2 3 4)
if [[ $base == s123 ]]; then first=3 counts=(4); fi
for ((offset=first; offset<=3; offset++)); do
    tag=extra$offset
    export W27_RECEIPT_DIR=$out/$tag
    mkdir "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$root/shared/order-trainer.py" --seed "$((1000 * offset + seed))" \
        --load-optimizer 0 --val-every -1 --run dummy \
        --source sft --model-tag parent --model-step 1416 --output-tag "$tag" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 25 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 2>&1 | tee "$out/$tag.log"
done
"$python" "$runner/study.py" build "$root" "$base" "$seed"
for count in "${counts[@]}"; do
    tag=tails$count
    "$python" "$root/shared/w5-capture.py" --model "sft:$tag:0" --output "$out/$tag.json" \
        --save-outputs "$out/$tag.predictions.jsonl" --diagnostics "$out/$tag.calls.json"
done
"$python" "$runner/study.py" publish "$root" "$base" "$seed"
touch "$out/done"
