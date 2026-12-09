#!/bin/bash
# Rebuild the selected d14 checkpoint from the repository root.
# Use a fresh NANOCHAT_BASE_DIR and run with NPROC=4 SFT_SEED=1.
# NPROC controls pretraining ranks. Both SFT stages use one rank as in the search.
set -euo pipefail

PRETRAIN_STEPS=4737
PARENT_HORIZON=2220
PARENT_STOP=1416
# The experiment used a 150-update LR schedule with a 100-update physical cap.
TAIL_HORIZON=150
TAIL_STOP=100
TAIL_SAVE_EVERY=25
TAIL_SELECTED=75

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat-cs433-experiment}"
NPROC="${NPROC:-1}"
SFT_SEED="${SFT_SEED:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
BASE_TAG=d14
PARENT_TAG=double-s$SFT_SEED
TAIL_TAG=t-s$SFT_SEED
SINGLE_GPU="${CUDA_VISIBLE_DEVICES:-0}"
SINGLE_GPU="${SINGLE_GPU%%,*}"

PREPARE_ARGS=()
PRETRAIN_BATCH=(--batch-size 512 --device-batch-size 32 --save-every 1000)
SFT_BATCH=(--batch-size 512 --device-batch-size 32)
EVAL_ARGS=()
# Smoke mode expects prepared pretraining sources in the scratch data directory.
# It still builds/checks SFT sources and retrains the fixed tokenizer.
if [[ ${EXPERIMENT_SMOKE:-0} == 1 ]]; then
    PREPARE_ARGS=(--only gsm8k,mbpp,tinygsm,metamathqa)
    PRETRAIN_STEPS=2
    PRETRAIN_BATCH=(--batch-size 16 --device-batch-size 2 --eval-every -1 --eval-tokens 8192 --sample-every -1)
    PARENT_HORIZON=6
    PARENT_STOP=2
    TAIL_HORIZON=4
    TAIL_STOP=3
    TAIL_SAVE_EVERY=1
    TAIL_SELECTED=2
    SFT_BATCH=(--batch-size 32 --device-batch-size 4 --eval-every -1 --eval-tokens 3072)
    EVAL_ARGS=(--max-problems 16)
fi
MODEL="sft:$TAIL_TAG:$TAIL_SELECTED"

uv sync --locked --extra gpu
source "${UV_PROJECT_ENVIRONMENT:-.venv}/bin/activate"

LAUNCH=(python -m)
SEP=()
if [ "$NPROC" -gt 1 ]; then
    LAUNCH=(torchrun --standalone "--nproc_per_node=$NPROC" -m)
    SEP=(--)
fi

python -m scripts.prepare_data --config configs/data/fullbudget-pretrain.json "${PREPARE_ARGS[@]}"
python -m scripts.tok_train

"${LAUNCH[@]}" scripts.base_train "${SEP[@]}" \
    --depth 14 --max-seq-len 1024 --window-pattern L --warmdown-ratio 0.25 \
    --mixture configs/mixtures/fullbudget-pretrain.json --num-iterations "$PRETRAIN_STEPS" \
    --model-tag "$BASE_TAG" --run "$WANDB_RUN" "${PRETRAIN_BATCH[@]}"

train_sft() {
    CUDA_VISIBLE_DEVICES="$SINGLE_GPU" torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
        --seed "$SFT_SEED" --max-seq-len 192 --load-optimizer 0 --val-every -1 \
        --run "$WANDB_RUN" "${SFT_BATCH[@]}" "$@"
}

train_sft --source base --model-tag "$BASE_TAG" --model-step "$PRETRAIN_STEPS" --output-tag "$PARENT_TAG" \
    --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --init-lr-frac 0.8 \
    --num-iterations "$PARENT_HORIZON" --stop-after "$PARENT_STOP" --save-every -1

train_sft --source sft --model-tag "$PARENT_TAG" --model-step "$PARENT_STOP" --output-tag "$TAIL_TAG" \
    --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --init-lr-frac 0.4 \
    --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
    --num-iterations "$TAIL_HORIZON" --stop-after "$TAIL_STOP" --save-every "$TAIL_SAVE_EVERY"

mkdir -p results
CUDA_VISIBLE_DEVICES="$SINGLE_GPU" python -m scripts.evaluate --model "$MODEL" "${EVAL_ARGS[@]}" \
    --output "results/$TAIL_TAG-$TAIL_SELECTED.json" --save-outputs "results/$TAIL_TAG-${TAIL_SELECTED}_outputs.jsonl"

python -m scripts.make_submission --model "$MODEL" --runner runs/experiment.sh \
    --data-card configs/data/experiment-card.json --out submission/
