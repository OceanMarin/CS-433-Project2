#!/bin/bash
# Run from the repository root. The W2 base used four L40S ranks.
set -euo pipefail

NPROC="${NPROC:-4}"
SUBMISSION_DIR="${SUBMISSION_DIR:-submission-split2}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat-w41b-split2}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled

uv sync --locked --extra gpu
source "${UV_PROJECT_ENVIRONMENT:-.venv}/bin/activate"
export PYTHONPATH="$PWD:$PWD/runs/sft-redesign${PYTHONPATH:+:$PYTHONPATH}"

LAUNCH=(python -m)
SEP=()
if (( NPROC > 1 )); then
    LAUNCH=(torchrun --standalone "--nproc_per_node=$NPROC" -m)
    SEP=(--)
fi

python -m scripts.prepare_data --config configs/data/fullbudget-pretrain.json
python -m scripts.tok_train

"${LAUNCH[@]}" scripts.base_train "${SEP[@]}" \
    --depth 14 --max-seq-len 1024 --window-pattern L --model-tag w2 --num-iterations 4737 \
    --batch-size 512 --device-batch-size 32 --matrix-lr 0.02 --warmdown-ratio 0.25 \
    --mixture configs/mixtures/fullbudget-pretrain.json --save-every 1000

export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
SINGLE_GPU="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${SINGLE_GPU%%,*}"
train_sft() {
    local receipt=$1 entry=$2
    shift 2
    export W27_RECEIPT_DIR="$NANOCHAT_BASE_DIR/$receipt"
    mkdir -p "$W27_RECEIPT_DIR"
    torchrun --standalone --nproc_per_node=1 -- runs/sft-redesign/adapter.py deterministic "$entry" -- \
        --load-optimizer 0 --val-every -1 "$@"
}

ingredients=()
for seed in 101 102; do
    parent="split2-parent-s$seed"
    tail="split2-tail-s$seed"
    train_sft "$parent-runtime" runs/submission-best/train_parent.py \
        --seed "$seed" --source base --model-tag w2 --model-step 4737 --output-tag "$parent" \
        --max-seq-len 512 --device-batch-size 12 --batch-size 192 --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 \
        --num-iterations 1149 --stop-after 733 --init-lr-frac 0.8 --save-every -1
    train_sft "$tail-runtime" scripts/chat_sft.py \
        --seed "$seed" --source sft --model-tag "$parent" --model-step 733 --output-tag "$tail" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 --mixture gsm8k:16,mbpp:8,tinygsm:0.125 \
        --num-iterations 150 --stop-after 25 --save-every 25 --init-lr-frac 0.4 \
        --warmdown-ratio 0.5 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
    ingredients+=("$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/model_000025.pt")
done

tag=split2-r01
python runs/weight-averaging/export_split2.py "${ingredients[@]}" \
    --out "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag"
model="sft:$tag:0"
mkdir -p "$NANOCHAT_BASE_DIR/evaluation"
python -m scripts.evaluate --model "$model" --output "$NANOCHAT_BASE_DIR/evaluation/$tag.json"
python -m scripts.make_submission --model "$model" --runner runs/experiment-split2.sh \
    --data-card runs/weight-averaging/w41b/submission-card.json --out "$SUBMISSION_DIR"
