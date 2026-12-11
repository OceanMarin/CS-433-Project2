#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w50=/scratch/bche/cs433-s123-push-d88fbf3-w50
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
export W60_SUB_SOUP=/scratch/bche/results/submission/w59-split2-t50-r01/policy
export W60_TAIL1=/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/nanochat/chatsft_checkpoints/split2-t50-tail-1-s52133
export W60_TAIL2=/scratch/bche/cs433-repro-split2-t50-05d4dc2/rerun-a/nanochat/chatsft_checkpoints/split2-t50-tail-2-s52134
export W60_BEST_SINGLE=/scratch/bche/results/submission/w38-stack512-short-s123-s42-t100/policy
export NANOCHAT_BASE_DIR=$root/nanochat
export PYTHONPATH="$runner:$repo"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export XDG_CACHE_HOME=$root/cache HF_HOME=$root/hf-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
