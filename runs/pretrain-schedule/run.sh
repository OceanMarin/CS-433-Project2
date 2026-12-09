#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
launch=("$python" -m torch.distributed.run --standalone)
sha256sum --quiet -c "$root/inputs.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

case "${1:?Use pretrain or sft}" in
pretrain)
    test ! -e "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag"
    "${launch[@]}" --nproc_per_node=4 "$runner/schedule_train.py" \
        --depth=12 --max-seq-len=1024 --window-pattern=L \
        --mixture="$w2/runner/configs/mixtures/fullbudget-pretrain.json" \
        --batch-size=512 --device-batch-size=32 --num-iterations="$base_steps" \
        --warmdown-ratio=0.25 --save-every=1000 --model-tag="$base_tag"
    "$python" "$runner/verify.py" base "$root"
    "${launch[@]}" --nproc_per_node=4 "$runner/bpb.py" "base:$base_tag:$base_steps" "$root/results/anneal-bpb.json"
    w2_nanochat=$w2/d12/nanochat
    if [[ -s $w2_nanochat/base_checkpoints/d12/model_006977.pt ]]; then
        NANOCHAT_BASE_DIR=$w2_nanochat "${launch[@]}" --nproc_per_node=4 "$runner/bpb.py" \
            "base:d12:$base_steps" "$root/results/w2-d12-bpb.json"
    fi
    ;;
sft)
    seeds=(1 2 42)
    seed=${seeds[SLURM_ARRAY_TASK_ID]}
    parent=double-s$seed
    tag=B-s$seed
    common=(--max-seq-len 192 --batch-size 512 --device-batch-size 32 --load-optimizer 0 --val-every -1 --run dummy)
    "${launch[@]}" --nproc_per_node=1 -- "$root/seeded_sft.py" --seed "$seed" \
        --source base --model-tag "$base_tag" --model-step "$base_steps" --output-tag "$parent" \
        --mixture "$parent_mixture" --num-iterations 2220 --init-lr-frac 0.8 \
        --warmdown-ratio 0.50 --final-lr-frac 0 --save-every 146 "${common[@]}"
    "$python" "$runner/verify.py" parent "$root" "$parent"
    train_tail() {
        local output_tag=$1 init_lr=$2 stop=$3
        "${launch[@]}" --nproc_per_node=1 -- "$root/tail_trainer.py" "$root/w5-trainer.py" \
            --seed "$seed" --source sft --model-tag "$parent" --model-step 1742 --output-tag "$output_tag" \
            --mixture "$tail_mixture" --num-iterations 150 --stop-after "$stop" --init-lr-frac "$init_lr" \
            --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --save-every 25 "${common[@]}"
    }
    evaluate_tail() {
        local output_tag=$1 step=$2
        local out=$root/results/$output_tag-$step
        "$python" -m scripts.evaluate --model "sft:$output_tag:$step" \
            --output "$out.json" --save-outputs "$out.predictions.jsonl"
    }
    train_tail "$tag" 0.8 100
    evaluate_tail "$tag" 75
    evaluate_tail "$tag" 100
    lower_lr=B-lr04-s$seed
    train_tail "$lower_lr" 0.4 75
    evaluate_tail "$lower_lr" 75
    ;;
*) exit 2 ;;
esac
