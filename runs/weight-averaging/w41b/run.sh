#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mode=${1:?Pass curve, train or budget}
plan=$mode
if [[ $mode == train ]]; then plan=budget; fi
sha256sum --quiet -c "$root/$plan.sha256"
case $mode in
    curve|budget)
        tag=$("$python" "$runner/design.py" "$root" blend "$mode" "$SLURM_ARRAY_TASK_ID")
        stem=$root/results/$tag
        "$python" -m scripts.evaluate --model "sft:$tag:0" --output "$stem.json" \
            --save-outputs "$stem.predictions.jsonl"
        "$python" "$runner/design.py" "$root" publish "$mode" "$SLURM_ARRAY_TASK_ID" "$archive"
        ;;
    train)
        read -r arm seed base step updates horizon < <(
            "$python" "$runner/design.py" "$root" branch "$SLURM_ARRAY_TASK_ID"
        )
        label=$arm-s$seed
        out=$root/branches/$label
        mkdir -p "$out"
        exec 9>"$out/run.lock"
        flock -n 9
        export NANOCHAT_BASE_DIR=$out/nanochat W38_ROOT=$w42 W38_PARENT_SEQUENCE=512
        mkdir "$NANOCHAT_BASE_DIR"
        for item in tokenizer data base_checkpoints; do
            ln -sT "$root/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
        done
        export CUBLAS_WORKSPACE_CONFIG=:4096:8
        train() {
            local stage=$1 wrapper=$2
            shift 2
            export W27_RECEIPT_DIR=$out/$stage
            mkdir -p "$W27_RECEIPT_DIR"
            "$torchrun" --standalone --nproc_per_node=1 -- "$w42/shared/adapter.py" deterministic \
                "$w42/shared/trainer.py" -- "$w42/shared/$wrapper" --seed "$seed" --load-optimizer 0 \
                --val-every -1 --run dummy "$@" 2>&1 | tee "$out/$stage.log"
        }
        echo "W41b arm=$arm seed=$seed base=$base step=$step parent_updates=$updates horizon=$horizon"
        train parent parent_rows.py --source base --model-tag "$base" --model-step "$step" \
            --output-tag parent --max-seq-len 512 --device-batch-size 12 --batch-size 192 \
            --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations "$horizon" \
            --stop-after "$updates" --init-lr-frac 0.8 --save-every -1
        train tail w5-trainer.py --source sft --model-tag parent --model-step "$updates" \
            --output-tag tail --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
            --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 25 --save-every 25 \
            --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
        "$python" "$runner/design.py" "$root" finish "$SLURM_ARRAY_TASK_ID"
        ;;
    *) exit 2 ;;
esac
