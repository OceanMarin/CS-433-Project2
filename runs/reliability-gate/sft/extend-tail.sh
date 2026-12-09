#!/usr/bin/env bash
set -euo pipefail
extension=$(cd "$(dirname "$0")" && pwd)
parents=/scratch/bche/cs433-reliability-gate-stacked-157b9025
source "$parents/recovery/setup.sh"
test "$W34_PROFILE" = stacked-rl
export PYTHONPATH="$runner:$PYTHONPATH" NANOCHAT_BASE_DIR=$extension/nanochat
export TORCHINDUCTOR_CACHE_DIR=$extension/cache/torchinductor TRITON_CACHE_DIR=$extension/cache/triton

case ${1:-} in
    prepare)
        exec 8>"$extension/prepare.lock"
        flock -n 8
        test ! -e "$extension/source.sha256"
        sha256sum --quiet -c "$root/source.sha256"
        sha256sum --quiet -c "$runner/source.sha256"
        sha256sum --quiet -c "$root/inputs.sha256"
        mkdir -p "$extension"/{logs,results} "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
        for item in data tokenizer; do
            link=$NANOCHAT_BASE_DIR/$item
            if [[ ! -L $link ]]; then ln -sT "$root/nanochat/$item" "$link"; fi
            test "$(readlink "$link")" = "$root/nanochat/$item"
        done
        "$python" "$extension/report-extension.py" "$root" "$extension" prepare
        for arm in control stacked; do
            for seed in 3 4 5; do
                tag=$arm-parent-s$seed
                link=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
                target=$root/nanochat/chatsft_checkpoints/$tag
                if [[ ! -L $link ]]; then ln -sT "$target" "$link"; fi
                test "$(readlink "$link")" = "$target"
            done
        done
        sha256sum "$extension/"*.sh "$extension/"*.py "$root/preflight.json" \
            "$NANOCHAT_BASE_DIR/chatsft_checkpoints/"*-parent-s*/meta_001416.json > "$extension/source.sha256"
        ;;
    check|submit)
        sha256sum --quiet -c "$extension/source.sha256"
        exec 8>"$extension/submit.lock"
        flock -n 8
        options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
                 -t 00:25:00 --array=0-5%3 --job-name=w34-stacked-full-tail
                 --output="$extension/logs/%A_%a.out" --error="$extension/logs/%A_%a.err"
                 --wrap="bash $extension/extend-tail.sh run")
        if [[ $1 == check ]]; then
            sbatch --test-only "${options[@]}"
        else
            test ! -e "$extension/job-id"
            job=$(sbatch --parsable "${options[@]}")
            printf '%s\n' "${job%%;*}" | tee "$extension/job-id"
        fi
        ;;
    run)
        sha256sum --quiet -c "$extension/source.sha256"
        read -r arm seed _ < <("$python" "$runner/report.py" parameters "$root" "$SLURM_ARRAY_TASK_ID")
        parent=$arm-parent-s$seed
        tail=$arm-s$seed
        exec 9>"$extension/results/$tail.lock"
        flock -n 9
        test ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tail"
        "$python" "$runner/report.py" parent "$root" "$arm" "$seed"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        printf '%s\n' "W34 default-mode fixed tail from saved $parent"
        "$venv/bin/torchrun" --standalone --nproc_per_node=1 -- "$root/shared/trainer.py" "$root/shared/w5-trainer.py" \
            --seed "$seed" --load-optimizer 0 --val-every -1 --run dummy \
            --source sft --model-tag "$parent" --model-step 1416 --output-tag "$tail" \
            --max-seq-len 192 --device-batch-size 32 --batch-size 512 \
            --mixture gsm8k:16,mbpp:8,tinygsm:0.125 --num-iterations 150 --stop-after 100 --save-every 25 \
            --init-lr-frac 0.4 --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02
        for step in 25 50 75 100; do
            "$python" "$extension/report-extension.py" "$root" "$extension" verify "$arm" "$seed" "$step"
            stem=$extension/results/$tail-$step
            "$python" -m scripts.evaluate --model "sft:$tail:$step" --output "$stem.json" \
                --save-outputs "$stem.predictions.jsonl"
        done
        touch "$extension/results/$tail.done"
        ;;
    collect)
        sha256sum --quiet -c "$extension/source.sha256"
        "$python" "$extension/report-extension.py" "$root" "$extension" collect
        ;;
    *)
        echo "Usage: $0 {prepare|check|submit|run|collect}" >&2
        exit 2
        ;;
esac
