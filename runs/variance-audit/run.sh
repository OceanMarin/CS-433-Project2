#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/source.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv

case "$1" in
    average)
        cohorts=(w2 s123 cold)
        cohort=${cohorts[SLURM_ARRAY_TASK_ID]}
        for seed in 1 2 42; do
            source_dir=$(tail_dir "$cohort" "$seed")
            tag=$cohort-avg-s$seed
            destination=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
            "$python" "$runner/average.py" "$source_dir" "$destination"
            "$python" "$runner/capture.py" --model "sft:$tag:100" --output "$root/results/$tag.json" \
                --save-outputs "$root/results/$tag.predictions.jsonl" \
                --trace "$root/results/$tag.trace.json"
            tag=$cohort-rerun75-s$seed
            control_dir=$NANOCHAT_BASE_DIR/chatsft_checkpoints/$tag
            ln -sT "$source_dir" "$control_dir"
            "$python" "$runner/capture.py" --model "sft:$tag:75" --output "$root/results/$tag.json" \
                --save-outputs "$root/results/$tag.predictions.jsonl" \
                --trace "$root/results/$tag.trace.json"
        done
        ;;
    probe)
        cd "$cold/repo"
        export PYTHONPATH="$cold/repo"
        for mode in default deterministic; do
            for repeat in a b; do
                tag=probe-$mode-$repeat
                (
                    if [[ $mode == deterministic ]]; then
                        export CUBLAS_WORKSPACE_CONFIG=:4096:8
                    fi
                    "$cold/repo/.venv/bin/python" "$runner/probe.py" "$mode" "$cold/repo/scripts/chat_sft.py" \
                        --source base --model-tag d14 --model-step 4737 --output-tag "$tag" \
                        --seed 1 --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 \
                        --batch-size 512 --val-every -1 --eval-every -1 --run dummy \
                        --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 \
                        --stop-after 8 --init-lr-frac 0.8 --save-every 4
                ) > "$root/logs/$tag.log" 2>&1 && touch "$root/results/$tag.done" || touch "$root/results/$tag.failed"
            done
        done
        test -f "$root/results/probe-default-a.done"
        test -f "$root/results/probe-default-b.done"
        ;;
    *) exit 2 ;;
esac
