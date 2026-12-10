#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
w42=/scratch/bche/cs433-stack512-confirm-w42-bfcd01
w52=/scratch/bche/cs433-weight-averaging-0d48585-w52
export PYTHONPATH="$runner:$repo" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled XDG_CACHE_HOME=$root/cache
export NANOCHAT_BASE_DIR=$w42/nanochat
cd "$repo"
sha256sum --quiet -c "$w42/source.sha256"
python=$repo/.venv/bin/python
out=$root/analysis
case ${SLURM_ARRAY_TASK_ID:?} in
    0|1)
        tags=(split2x2-r02 split2x2-r01)
        tag=${tags[SLURM_ARRAY_TASK_ID]}
        for tail in tail1 tail2 tail3 tail4; do
            source=$w52/runs/$tag/nanochat/chatsft_checkpoints/$tail
            stem=$out/w52-ingredient-$tag-$tail
            "$python" -m scripts.evaluate --model "$source:25" --output "$stem.json" \
                --save-outputs "$stem.predictions.jsonl.tmp"
            mv "$stem.predictions.jsonl.tmp" "$stem.predictions.jsonl"
        done
        ;;
    2)
        "$python" "$runner/mitigation.py" "$root"
        for tag in r05-left75 r05-right75; do
            stem=$out/$tag
            "$python" -m scripts.evaluate --model "$root/mitigation/$tag:0" --output "$stem.json" \
                --save-outputs "$stem.predictions.jsonl.tmp"
            mv "$stem.predictions.jsonl.tmp" "$stem.predictions.jsonl"
        done
        ;;
    *) exit 2 ;;
esac
