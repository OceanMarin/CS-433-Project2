#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
if [[ ${1:-} == submit ]]; then
    test -s "$root/source.sha256"
    exec 8>"$root/submit.lock"
    flock -n 8
    test ! -e "$root/probe-torchrun-job-id"
    sha256sum "$runner/probe-torchrun.sh" > "$root/probe-torchrun.sha256"
    job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=32G \
        -t 00:35:00 --job-name=w22-probe-ddp --output="$root/logs/%j.out" \
        --error="$root/logs/%j.err" --wrap="bash $runner/probe-torchrun.sh")
    printf '%s\n' "${job%%;*}" | tee "$root/probe-torchrun-job-id"
    exit
fi
sha256sum -c "$root/source.sha256"
sha256sum -c "$root/probe-torchrun.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv
cd "$cold/repo"
export PYTHONPATH="$cold/repo"
for mode in default deterministic; do
    for repeat in a b; do
        tag=probe-torchrun-$mode-$repeat
        (
            if [[ $mode == deterministic ]]; then
                export CUBLAS_WORKSPACE_CONFIG=:4096:8
            fi
            "$cold/repo/.venv/bin/torchrun" --standalone --nproc_per_node=1 -- \
                "$runner/probe.py" "$mode" "$cold/repo/scripts/chat_sft.py" \
                --source base --model-tag d14 --model-step 4737 --output-tag "$tag" \
                --seed 1 --load-optimizer 0 --max-seq-len 192 --device-batch-size 32 \
                --batch-size 512 --val-every -1 --eval-every -1 --run dummy \
                --mixture gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1 --num-iterations 2220 \
                --stop-after 8 --init-lr-frac 0.8 --save-every 4
        ) > "$root/logs/$tag.log" 2>&1 && touch "$root/results/$tag.done" || touch "$root/results/$tag.failed"
    done
done
test -f "$root/results/probe-torchrun-default-a.done"
test -f "$root/results/probe-torchrun-default-b.done"
