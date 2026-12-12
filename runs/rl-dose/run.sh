#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

test -f "$root/prepared"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/inputs.sha256"

stage=${1:?Pass stage0, stage1, stage2, or stage3}
slot=${SLURM_ARRAY_TASK_ID:?}
seeds=(1 2 42)

eval_and_trace() {
    local model_spec=$1 out=$2
    "$python" -m scripts.evaluate --model "$model_spec" \
        --output "$out/eval.json" --save-outputs "$out/eval.predictions.jsonl"
    "$python" "$runner/trace_replay.py" "$model_spec" \
        "$out/traces.jsonl" --reference "$out/eval.predictions.jsonl"
}

check_gpu() {
    local out=$1
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$out/gpu.txt"
    grep -q "NVIDIA L40S" "$out/gpu.txt"
}

run_rl_arm() {
    local arm=$1 base=$2 seed=$3 m_tok=$4 c_tok=$5
    local tail_dir=$root/runs/tail25-$base-s$seed
    test -f "$tail_dir/done"
    local out=$root/runs/$arm-$base-s$seed
    mkdir -p "$out"
    exec 9>"$out/run.lock"
    flock -n 9
    if [[ -f $out/done ]]; then
        echo "Already complete: $out"
        return 0
    fi
    check_gpu "$out"
    export NANOCHAT_BASE_DIR=$out/nanochat
    mkdir -p "$NANOCHAT_BASE_DIR/chatsft_checkpoints/tail25"
    ln -sfn "$root/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
    ln -sfn "$root/nanochat/data" "$NANOCHAT_BASE_DIR/data"
    ln -sf "$tail_dir/nanochat/chatsft_checkpoints/tail25/model_000025.pt" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/tail25/model_000025.pt"
    ln -sf "$tail_dir/nanochat/chatsft_checkpoints/tail25/meta_000025.json" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/tail25/meta_000025.json"

    local tag="rl-$arm-$base-s$seed"
    local step=""
    if step=$("$python" "$runner/verify.py" verify-rl "$root" "$arm" "$base" "$seed" "$m_tok" "$c_tok" 2>/dev/null); then
        echo "W54 $stage reusing verified RL checkpoint arm=$arm base=$base seed=$seed step=$step"
    else
        rm -rf "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag"
        echo "W54 $stage arm=$arm base=$base seed=$seed math=$m_tok code=$c_tok"
        "$python" -m scripts.chat_rl \
            --source sft --model-tag tail25 --model-step 25 \
            --output-tag "$tag" \
            --math-tokens "$m_tok" --code-tokens "$c_tok" \
            --save-every 25 --run dummy 2>&1 | tee "$out/rl.log"
        step=$("$python" "$runner/verify.py" verify-rl "$root" "$arm" "$base" "$seed" "$m_tok" "$c_tok")
    fi
    printf '%s\n' "$step" > "$out/rl_step"
    eval_and_trace "rl:$tag:$step" "$out"
    "$python" "$runner/verify.py" archive-rl "$root" "$arm" "$base" "$seed" "$step" "$archive"
    touch "$out/done"
}

case "$stage" in
    stage0)
        bases=(w2 s123)
        base=${bases[slot/3]}
        seed=${seeds[slot%3]}
        out=$root/runs/tail25-$base-s$seed
        mkdir -p "$out"
        exec 9>"$out/run.lock"
        flock -n 9
        if [[ -f $out/done ]]; then
            echo "Already complete: $out"
            exit 0
        fi
        check_gpu "$out"
        export NANOCHAT_BASE_DIR=$out/nanochat
        mkdir -p "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
        ln -sfn "$root/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
        ln -sfn "$root/nanochat/data" "$NANOCHAT_BASE_DIR/data"
        if [[ $base == w2 ]]; then
            parent_src=$w38_orig/runs/w2-stack512-s$seed/nanochat/chatsft_checkpoints/parent
        else
            parent_src=$w38_supp/runs/s123-stack512-short-s$seed/nanochat/chatsft_checkpoints/parent
        fi
        ln -sfn "$parent_src" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/parent"
        rm -rf "$NANOCHAT_BASE_DIR/chatsft_checkpoints/tail25"
        export W27_RECEIPT_DIR=$out/tail
        mkdir -p "$W27_RECEIPT_DIR"
        echo "W54 stage0 tail25 base=$base seed=$seed"
        "$torchrun" --standalone --nproc_per_node=1 -- "$root/shared/adapter.py" deterministic \
            "$root/shared/trainer.py" -- "$root/shared/w5-trainer.py" --seed "$seed" --load-optimizer 0 \
            --val-every -1 --run dummy --source sft --model-tag parent --model-step 1416 \
            --output-tag tail25 --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
            --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 25 --save-every 25 \
            --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 2>&1 | tee "$out/tail.log"

        "$python" "$runner/verify.py" verify-tail "$root" "$base" "$seed" | tee "$out/tail_verify.json"
        eval_and_trace "sft:tail25:25" "$out"
        touch "$out/done"
        ;;

    stage1)
        arms=(math-1m math-3m math-5m code-1m code-3m code-5m)
        m_toks=(1000000 3000000 5000000 0 0 0)
        c_toks=(0 0 0 1000000 3000000 5000000)
        arm_idx=$((slot / 3))
        seed=${seeds[slot % 3]}
        run_rl_arm "${arms[arm_idx]}" "w2" "$seed" "${m_toks[arm_idx]}" "${c_toks[arm_idx]}"
        ;;

    stage2)
        read -r m_tok c_tok selected < <("$python" "$runner/verify.py" gate-stage2 "$root")
        echo "Stage 2 gate selected $selected -> mix math=$m_tok code=$c_tok"
        seed=${seeds[slot]}
        run_rl_arm "mix-best" "w2" "$seed" "$m_tok" "$c_tok"
        ;;

    stage3)
        read -r m_tok c_tok selected < <("$python" "$runner/verify.py" gate-stage3 "$root")
        echo "Stage 3 gate selected $selected -> port to s123 math=$m_tok code=$c_tok"
        seed=${seeds[slot]}
        run_rl_arm "s123-best" "s123" "$seed" "$m_tok" "$c_tok"
        ;;

    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
