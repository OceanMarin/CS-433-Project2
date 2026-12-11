#!/bin/bash
# Run from the repository root. The W2 base used four L40S ranks.
set -euo pipefail

NPROC="${NPROC:-4}"
SUBMISSION_DIR="${SUBMISSION_DIR:-submission-rl-code}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat-w53-rl-code}"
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
python -m scripts.prepare_data --rl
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
for seed in 53201 53202; do
    parent="w53-parent-s$seed"
    tail="w53-tail-s$seed"
    train_sft "$parent-runtime" runs/submission-best/train_parent.py \
        --seed "$seed" --source base --model-tag w2 --model-step 4737 --output-tag "$parent" \
        --max-seq-len 512 --device-batch-size 12 --batch-size 192 --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 \
        --num-iterations 716 --stop-after 457 --init-lr-frac 0.8 --save-every -1
    train_sft "$tail-runtime" scripts/chat_sft.py \
        --seed "$seed" --source sft --model-tag "$parent" --model-step 457 --output-tag "$tail" \
        --max-seq-len 192 --device-batch-size 32 --batch-size 512 --mixture gsm8k:16,mbpp:8,tinygsm:0.125 \
        --num-iterations 150 --stop-after 25 --save-every 25 --init-lr-frac 0.4 \
        --warmdown-ratio 0.5 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
    ingredients+=("$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/model_000025.pt")
done

ctrl_tag=no-rl-control-r02
python runs/weight-averaging/export_split2.py "${ingredients[@]}" \
    --expected-flops 2938105094791495680 \
    --out "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$ctrl_tag"

rl_tag=soup-then-rl-code-r02
python -m scripts.chat_rl --source sft --model-tag "$ctrl_tag" --model-step 0 \
    --output-tag "$rl_tag" --math-tokens 0 --code-tokens 40000000 --save-every 200

model="rl:$rl_tag"
mkdir -p "$NANOCHAT_BASE_DIR/evaluation"
python -m scripts.evaluate --model "$model" --output "$NANOCHAT_BASE_DIR/evaluation/$rl_tag.json"
python -m scripts.make_submission --model "$model" --runner runs/submission-rl-code/experiment.sh \
    --data-card runs/submission-rl-code/data_card.json --out "$SUBMISSION_DIR"
