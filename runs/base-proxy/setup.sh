#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
cold=/scratch/bche/cs433-d14-cold-d7ad205.bbnP6B
repo=$cold/repo
python=/scratch/bche/cs433-marin-integration-9796ab9/repo/.venv/bin/python
final=/scratch/bche/cs433-sft-final-d14-9796ab9
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat
tokenizer=$final/nanochat/tokenizer
suite=$repo/data/val
export PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled NANOCHAT_BASE_DIR="$root/nanochat"
export XDG_CACHE_HOME="$root/cache" TORCHINDUCTOR_CACHE_DIR="$root/cache/torchinductor" TRITON_CACHE_DIR="$root/cache/triton"
cd "$repo"
