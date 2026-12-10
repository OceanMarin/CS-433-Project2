#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mode=${1:?Pass train or soup}
index=${SLURM_ARRAY_TASK_ID:?}

evaluate() {
    local model=$1 stem=$2
    "$python" -m scripts.evaluate --model "$model" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl"
}

if [[ $mode == train ]]; then
    read -r arm seed base horizon seq micro batch mix < <(
        "$python" "$runner/study.py" "$root" branch "$index"
    )
    out=$root/branches/$arm-s$seed
    mkdir -p "$out"
    exec 9>"$out/run.lock"
    flock -n 9
    export NANOCHAT_BASE_DIR=$out/nanochat W38_ROOT=$w42 W38_PARENT_SEQUENCE=512
    if [[ $arm == w51-s123-magicoder ]]; then export W38_ROOT=$w44; fi
    if [[ ! -d $NANOCHAT_BASE_DIR ]]; then
        mkdir "$NANOCHAT_BASE_DIR"
        for name in tokenizer data base_checkpoints; do
            ln -sT "$root/nanochat/$name" "$NANOCHAT_BASE_DIR/$name"
        done
    fi
    train() {
        local stage=$1 wrapper=$2
        shift 2
        export W27_RECEIPT_DIR=$out/$stage
        mkdir -p "$W27_RECEIPT_DIR"
        CUBLAS_WORKSPACE_CONFIG=:4096:8 "$torchrun" --standalone --nproc_per_node=1 -- \
            "$w42/shared/adapter.py" deterministic "$w42/shared/trainer.py" -- "$w42/shared/$wrapper" \
            --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
    }
    wrapper=parent_rows.py
    if [[ $seq == 256 ]]; then wrapper=w5-trainer.py; fi
    echo "W51 arm=$arm seed=$seed base=$base parent_sequence=$seq horizon=$horizon"
    if [[ ! -f $out/nanochat/chatsft_checkpoints/parent/meta_000733.json ]]; then
        train parent "$wrapper" --source base --model-tag "$base" --model-step 4737 \
            --output-tag parent --max-seq-len "$seq" --device-batch-size "$micro" --batch-size "$batch" \
            --mixture "$mix" --num-iterations "$horizon" --stop-after 733 --init-lr-frac 0.8 --save-every -1
    fi
    if [[ ! -f $out/nanochat/chatsft_checkpoints/tail/meta_000025.json ]]; then
        train tail w5-trainer.py --source sft --model-tag parent --model-step 733 \
            --output-tag tail --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
            --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 25 --save-every 25 \
            --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
    fi
    evaluate sft:tail:25 "$out/tail-25"
    "$python" "$runner/study.py" "$root" finish "$index"
elif [[ $mode == soup ]]; then
    tag=$("$python" "$runner/study.py" "$root" blend "$index")
    evaluate "sft:$tag:0" "$root/results/$tag"
    "$python" "$runner/study.py" "$root" publish "$index" "$archive"
else
    exit 2
fi
