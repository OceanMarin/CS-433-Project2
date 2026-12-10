#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"

mode=${1:?Pass screen or extend}
slot=${SLURM_ARRAY_TASK_ID:?}
read -r arm seed mixB seqB microB batchB mixC seqC microC batchC magicoder_flag < <(
    "$python" "$runner/study.py" parameters "$root" "$mode" "$slot"
)
label=$arm-s$seed
out=$root/runs/$label
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test ! -e "$out/done"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
test "$(cat "$out/gpu.txt")" = 'NVIDIA L40S, 46068 MiB, 560.35.03'
echo "W56 $mode $label (B: $mixB seq=$seqB micro=$microB batch=$batchB; C: $mixC seq=$seqC micro=$microC batch=$batchC magicoder=$magicoder_flag)"

source_dir=$("$python" "$runner/study.py" source "$root" "$seed")
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir -p "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
for item in tokenizer data base_checkpoints; do
    ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
done
ln -sT "$source_dir/nanochat/chatsft_checkpoints/parent" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent"

train_tail() {
    local tag=$1 order_seed=$2 mix=$3 seq=$4 micro=$5 batch=$6 use_magicoder=$7
    export W27_RECEIPT_DIR=$out/$tag
    mkdir "$W27_RECEIPT_DIR"
    local extra=()
    if [[ $use_magicoder == 1 ]]; then
        extra=(--magicoder-selection "$root/selection/512.json")
    fi
    "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$runner/tail_trainer.py" --seed "$order_seed" "${extra[@]}" \
        --load-optimizer 0 --val-every -1 --run dummy \
        --source sft --model-tag parent --model-step 1416 --output-tag "$tag" \
        --max-seq-len "$seq" --device-batch-size "$micro" --batch-size "$batch" \
        --mixture "$mix" --num-iterations 150 --stop-after 25 --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
        2>&1 | tee "$out/$tag.log"
}

train_tail tailB "$((1000 + seed))" "$mixB" "$seqB" "$microB" "$batchB" 0
train_tail tailC "$((2000 + seed))" "$mixC" "$seqC" "$microC" "$batchC" "$magicoder_flag"

"$python" "$runner/study.py" build "$root" "$arm" "$seed"
"$python" "$root/shared/w5-capture.py" --model "sft:soup:0" --output "$out/soup.json" \
    --save-outputs "$out/soup.predictions.jsonl" --diagnostics "$out/soup.calls.json"
"$python" "$runner/study.py" publish "$root" "$arm" "$seed"
touch "$out/done"
