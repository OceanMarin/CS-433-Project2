#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"

mode=${1:?Pass fresh or soup}
slot=${SLURM_ARRAY_TASK_ID:?}
late=(3 4 5)
early=(1 2 42)
case $mode in
    fresh)
        arms=(control low stacked)
        arm=${arms[slot/3]}
        seed=${late[slot%3]}
        label=$arm-s123-s$seed
        ;;
    soup)
        if (( slot < 3 )); then seed=${late[slot]}; else seed=${early[slot-3]}; fi
        label=soups-s123-s$seed
        ;;
    *) exit 2 ;;
esac
out=$root/runs/$label
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test ! -e "$out/done"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
test "$(cat "$out/gpu.txt")" = 'NVIDIA L40S, 46068 MiB, 560.35.03'
echo "W50 $mode $label"
export NANOCHAT_BASE_DIR=$out/nanochat
mkdir "$NANOCHAT_BASE_DIR"
for item in tokenizer data base_checkpoints; do
    ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
done

train() {
    local stage=$1 wrapper=$2 order_seed=$3
    shift 3
    export W27_RECEIPT_DIR=$out/$stage
    mkdir "$W27_RECEIPT_DIR"
    "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
        "$root/shared/trainer.py" -- "$root/shared/$wrapper" --seed "$order_seed" --load-optimizer 0 \
        --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
}
tail_train() {
    local tag=$1 wrapper=$2 order_seed=$3 stop=$4
    train "$tag" "$wrapper" "$order_seed" --source sft --model-tag parent --model-step 1416 \
        --output-tag "$tag" --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after "$stop" --save-every 25 \
        --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
}
evaluate() {
    local tag=$1 step=$2 stem=$3
    "$python" "$root/shared/w5-capture.py" --model "sft:$tag:$step" --output "$out/$stem.json" \
        --save-outputs "$out/$stem.predictions.jsonl" --diagnostics "$out/$stem.calls.json"
}

if [[ $mode == fresh ]]; then
    mix=gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1
    seq=512 micro=12 batch=192 wrapper=parent_rows.py
    case $arm in
        low) mix+=,magicoder:5 ;;
        stacked) seq=256 micro=24 batch=384 wrapper=w5-trainer.py ;;
    esac
    train parent "$wrapper" "$seed" --source base --model-tag s123 --model-step 4737 \
        --output-tag parent --max-seq-len "$seq" --device-batch-size "$micro" --batch-size "$batch" \
        --mixture "$mix" --num-iterations 1416 --stop-after 1416 --init-lr-frac 0.8 --save-every -1
    tail_train tail w5-trainer.py "$seed" 100
    "$python" "$runner/report.py" verify "$root" "$arm" "$seed"
    for step in 25 50 75 100; do
        evaluate tail "$step" "tail-$step"
    done
    "$python" "$runner/report.py" publish "$root" "$arm" "$seed"
else
    source_dir=$("$python" "$runner/report.py" soup-source "$root" "$seed")
    source_checkpoints=$source_dir/nanochat/chatsft_checkpoints
    mkdir "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
    ln -sT "$source_checkpoints/parent" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent"
    ln -sT "$source_checkpoints/tail" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/tail"
    if (( slot >= 3 )); then
        ln -sT "$w38/runs/s123-stacked-s$seed/nanochat/chatsft_checkpoints/tail" \
            "$NANOCHAT_BASE_DIR/chatsft_checkpoints/stacked-tail"
        evaluate tail 25 tail-25
        evaluate stacked-tail 25 stacked-tail-25
    fi
    tail_train extra1 order-trainer.py "$((1000 + seed))" 25
    tail_train extra2 order-trainer.py "$((2000 + seed))" 25
    "$python" "$runner/report.py" build-soups "$root" "$seed"
    for tag in tails2 tails3; do
        evaluate "$tag" 0 "$tag"
    done
    "$python" "$runner/report.py" publish-soups "$root" "$seed"
fi
touch "$out/done"
