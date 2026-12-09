#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$runner")
parent=/scratch/bche/cs433-sft-final-d14-9796ab9
scout=/scratch/bche/cs433-rl-scout-f9839b8
w25=/scratch/bche/cs433-rl-in-budget-w25-22ea1327
base=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
venv=$repo/.venv
python=$venv/bin/python
export PYTHONPATH="$repo:$parent/shared:$w25/runner" NANOCHAT_BASE_DIR=$root/nanochat
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled HF_HUB_OFFLINE=1
cd "$repo"
sha256sum --quiet -c "$w25/runner/frozen.sha256"
sha256sum --quiet -c "$runner/frozen-sft.sha256"
