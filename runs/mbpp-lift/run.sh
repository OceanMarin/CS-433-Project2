#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
index=${SLURM_ARRAY_TASK_ID:?}
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version --format=csv
nvidia-smi topo -m

if [[ $1 == base ]]; then
    arm=${base_arms[index]}
    out=$root/$arm
    export NANOCHAT_BASE_DIR=$out/nanochat
    mkdir -p "$NANOCHAT_BASE_DIR"
    ln -sT "$corpus/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
    ln -sT "$corpus/data" "$NANOCHAT_BASE_DIR/data"
    "$venv/bin/torchrun" --standalone --nproc_per_node=4 -m scripts.base_train -- \
        --depth=14 --max-seq-len=1024 --window-pattern=L --mixture="$(mixture "$arm")" \
        --batch-size=512 --device-batch-size=32 --num-iterations=4737 --model-tag=d14 \
        --warmdown-ratio=0.25 --save-every=1000 2>&1 | tee "$out/base.log"
    "$python" "$runner/report.py" base "$root" "$arm" "$(mixture "$arm")"
    exit
fi

case "$1" in
    fixed)
        arms=(tail-control tail-sl384)
        arm=${arms[index / 3]}
        ;;
    fresh)
        arm=${base_arms[index / 3]}
        ;;
    *) exit 2 ;;
esac
seed=${seeds[index % 3]}
out=$root/$arm/s$seed
export NANOCHAT_BASE_DIR=$out/nanochat
parent=$parent_prefix-s$seed
tail=t-s$seed
mkdir -p "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints,data} "$out/results"
ln -sT "$corpus/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
ln -sT "$final/nanochat/data/sft" "$NANOCHAT_BASE_DIR/data/sft"

train() {
    local stage=$1
    shift
    export W27_RECEIPT_DIR=$out/$stage-environment
    mkdir "$W27_RECEIPT_DIR"
    "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$strict" deterministic "$final/shared/trainer.py" -- \
        "$final/shared/w5-trainer.py" --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy "$@" \
        2>&1 | tee "$out/$stage.log"
}

if [[ $1 == fresh ]]; then
    "$python" "$runner/report.py" base "$root" "$arm" "$(mixture "$arm")"
    ln -sT "$root/$arm/nanochat/base_checkpoints/d14" "$NANOCHAT_BASE_DIR/base_checkpoints/d14"
    train parent --source base --model-tag d14 --model-step 4737 --output-tag "$parent" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
        --mixture "$parent_mix" --num-iterations 2220 --stop-after 1416 --init-lr-frac 0.8 --save-every -1
else
    ln -sT "$parent_root/nanochat/chatsft_checkpoints/$parent" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$parent"
fi
seq=192
if [[ $arm == tail-sl384 ]]; then seq=384; fi
train tail --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
    --max-seq-len "$seq" --device-batch-size "$((6144 / seq))" --batch-size "$((98304 / seq))" \
    --mixture "$tail_mix" --num-iterations 150 --stop-after 100 --save-every 25 \
    --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
for step in 50 75 100; do
    stem=$out/results/$tail-$step
    "$python" "$final/shared/w5-capture.py" --model "sft:$tail:$step" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
touch "$out/done"
