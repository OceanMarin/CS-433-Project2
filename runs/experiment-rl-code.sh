#!/usr/bin/env bash
# Run from the checkout root. W2 was trained on four L40S ranks.
set -euo pipefail

prepare_base() {
    local nproc=${NPROC:-4}
    local launch=(python -m) separator=()
    if (( nproc > 1 )); then
        launch=(torchrun --standalone "--nproc_per_node=$nproc" -m)
        separator=(--)
    fi
    python -m scripts.prepare_data --config configs/data/fullbudget-pretrain.json
    python -m scripts.prepare_data --rl
    python -m scripts.tok_train
    "${launch[@]}" scripts.base_train "${separator[@]}" \
        --depth 14 --max-seq-len 1024 --window-pattern L --model-tag w2 --num-iterations 4737 \
        --batch-size 512 --device-batch-size 32 --matrix-lr 0.02 --warmdown-ratio 0.25 \
        --mixture configs/mixtures/fullbudget-pretrain.json --save-every 1000
}

run_policy() {
    local repo=$PWD compat=$PWD/runs/repro-rl-code/compat
    local single_gpu=${CUDA_VISIBLE_DEVICES:-0}
    export CUDA_VISIBLE_DEVICES="${single_gpu%%,*}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
    export PYTHONPATH="$repo:$repo/runs/sft-redesign${PYTHONPATH:+:$PYTHONPATH}"
    export W38_ROOT="$NANOCHAT_BASE_DIR/w53-parent-view" W38_PARENT_SEQUENCE=512
    mkdir -p "$W38_ROOT"/{shared,selection}
    ln -sT "$repo/runs/sft-calculator/trainer.py" "$W38_ROOT/shared/w5-trainer.py"
    python runs/repro-rl-code/audit.py select "$W38_ROOT/selection/512.json"

    local seed parent tail
    local inputs=()
    for seed in 53201 53202; do
        parent="w53-parent-s$seed"
        tail="w53-tail-s$seed"
        # W53 used frozen seed and stop-at-update wrappers. Keep the
        # checkout cwd because the trainer resolves the official solver there.
        (
            export CUBLAS_WORKSPACE_CONFIG=:4096:8 W27_RECEIPT_DIR="$NANOCHAT_BASE_DIR/$parent-runtime"
            mkdir -p "$W27_RECEIPT_DIR"
            torchrun --standalone --nproc_per_node=1 -- "$repo/runs/sft-redesign/adapter.py" deterministic \
                "$compat/launch.py" -- "$repo/runs/sft-redesign/parent_rows.py" \
                --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy \
                --source base --model-tag w2 --model-step 4737 --output-tag "$parent" \
                --max-seq-len 512 --device-batch-size 12 --batch-size 192 \
                --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 716 \
                --stop-after 457 --init-lr-frac 0.8 --save-every -1
            export W27_RECEIPT_DIR="$NANOCHAT_BASE_DIR/$tail-runtime"
            mkdir -p "$W27_RECEIPT_DIR"
            torchrun --standalone --nproc_per_node=1 -- "$repo/runs/sft-redesign/adapter.py" deterministic \
                "$compat/launch.py" -- "$repo/runs/sft-calculator/trainer.py" \
                --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy \
                --source sft --model-tag "$parent" --model-step 457 --output-tag "$tail" \
                --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
                --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 25 \
                --save-every 25 --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
        )
        inputs+=("$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail/model_000025.pt")
    done

    local ctrl_tag=no-rl-control-r02 rl_tag=soup-then-rl-code-r02
    local rl_dir=$NANOCHAT_BASE_DIR/chatrl_checkpoints/$rl_tag final_step
    python runs/weight-averaging/export_split2.py "${inputs[@]}" \
        --expected-flops 2938105094791495680 --out "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$ctrl_tag"

    # Stock RL retains the original 40M-token target and per-problem seeding.
    python -m scripts.chat_rl --source sft --model-tag "$ctrl_tag" --model-step 0 \
        --output-tag "$rl_tag" --math-tokens 0 --code-tokens 40000000 --save-every 200 \
        2>&1 | tee "$NANOCHAT_BASE_DIR/rl.log"

    # Evaluation and packaging are conditional on the measured terminal ledger.
    # RL FLOPs accumulate monotonically, so its final ledger also bounds earlier steps.
    final_step=$(python runs/repro-rl-code/audit.py budget "$rl_dir")
    python -m scripts.make_submission --model "rl:$rl_tag:$final_step" \
        --runner runs/experiment-rl-code.sh --data-card runs/submission-rl-code/data_card.json \
        --out "$SUBMISSION_DIR"
    python -m scripts.evaluate --submission "$SUBMISSION_DIR" \
        --output "$NANOCHAT_BASE_DIR/evaluation.json" --save-outputs "$NANOCHAT_BASE_DIR/predictions.jsonl"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$PWD/.nanochat-w53-rl-code}"
    export SUBMISSION_DIR="${SUBMISSION_DIR:-submission-rl-code}"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
    mkdir -p "$NANOCHAT_BASE_DIR"
    NANOCHAT_BASE_DIR=$(cd "$NANOCHAT_BASE_DIR" && pwd)
    uv sync --locked --extra gpu
    source "${UV_PROJECT_ENVIRONMENT:-.venv}/bin/activate"
    prepare_base
    run_policy
fi
