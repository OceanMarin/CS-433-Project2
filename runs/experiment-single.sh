#!/bin/bash
# Run from the repository root. The original base trained on four L40S GPUs.
set -euo pipefail

NPROC="${NPROC:-4}"
BASE_STEPS=4737
PARENT_STEPS=1416
TAIL_HORIZON=150
TAIL_STEP=100
BASE_TAG=mixed-s123
PARENT_TAG=parent
TAIL_TAG=w38-stack512-short-s42
SUBMISSION_DIR="${SUBMISSION_DIR:-submission}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat-w38-s123-s42}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled

BASE_SHAPE=(--depth 14 --batch-size 512 --device-batch-size 32)
PARENT_BATCH=(--batch-size 192 --device-batch-size 12)
TAIL_BATCH=(--batch-size 512 --device-batch-size 32)
BASE_DIAGNOSTICS=(--save-every 1000)
SFT_DIAGNOSTICS=()
EVAL_ARGS=()
if [[ ${EXPERIMENT_SMOKE:-0} == 1 ]]; then
    NPROC=1
    BASE_STEPS=2
    PARENT_STEPS=2
    TAIL_HORIZON=4
    TAIL_STEP=3
    BASE_SHAPE=(--depth 4 --batch-size 16 --device-batch-size 2)
    PARENT_BATCH=(--batch-size 8 --device-batch-size 2)
    TAIL_BATCH=(--batch-size 16 --device-batch-size 4)
    BASE_DIAGNOSTICS=(--eval-every -1 --eval-tokens 8192 --sample-every -1)
    SFT_DIAGNOSTICS=(--eval-every -1 --eval-tokens 3072)
    EVAL_ARGS=(--max-problems 16)
fi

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

mkdir -p "$NANOCHAT_BASE_DIR/initialization"
# The seed adapter runs scripts.base_train with isolated seed-123 initialization.
"${LAUNCH[@]}" runs.pretrain-d14-check.initialize "${SEP[@]}" scripts/base_train.py \
    --init-seed 123 --init-audit-dir "$NANOCHAT_BASE_DIR/initialization" \
    --max-seq-len 1024 --window-pattern L --warmdown-ratio 0.25 --matrix-lr 0.02 \
    --mixture fineweb:0.2,finemath_fullbudget:0.4,codeparrot_fullbudget:0.4 \
    --num-iterations "$BASE_STEPS" --model-tag "$BASE_TAG" "${BASE_SHAPE[@]}" "${BASE_DIAGNOSTICS[@]}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
SINGLE_GPU="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${SINGLE_GPU%%,*}"
train_sft() {
    local stage=$1 entry=$2
    shift 2
    export W27_RECEIPT_DIR="$NANOCHAT_BASE_DIR/$stage-runtime"
    mkdir -p "$W27_RECEIPT_DIR"
    torchrun --standalone --nproc_per_node=1 -- runs/sft-redesign/adapter.py deterministic "$entry" -- \
        --seed 42 --load-optimizer 0 --val-every -1 "${SFT_DIAGNOSTICS[@]}" "$@"
}

train_sft parent runs/submission-best/train_parent.py \
    --source base --model-tag "$BASE_TAG" --model-step "$BASE_STEPS" --output-tag "$PARENT_TAG" \
    --max-seq-len 512 "${PARENT_BATCH[@]}" --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 \
    --num-iterations "$PARENT_STEPS" --stop-after "$PARENT_STEPS" --init-lr-frac 0.8 --save-every -1

train_sft tail scripts/chat_sft.py \
    --source sft --model-tag "$PARENT_TAG" --model-step "$PARENT_STEPS" --output-tag "$TAIL_TAG" \
    --max-seq-len 192 "${TAIL_BATCH[@]}" --mixture gsm8k:16,mbpp:8,tinygsm:0.125 \
    --num-iterations "$TAIL_HORIZON" --stop-after "$TAIL_STEP" --save-every 25 --init-lr-frac 0.4 \
    --warmdown-ratio 0.5 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02

MODEL="sft:$TAIL_TAG:$TAIL_STEP"
mkdir -p "$NANOCHAT_BASE_DIR/evaluation"
python -m scripts.evaluate --model "$MODEL" "${EVAL_ARGS[@]}" \
    --output "$NANOCHAT_BASE_DIR/evaluation/selected.json"
python -m scripts.make_submission --model "$MODEL" --runner runs/experiment-single.sh \
    --data-card runs/submission-best/card-notes.json --out "$SUBMISSION_DIR"
