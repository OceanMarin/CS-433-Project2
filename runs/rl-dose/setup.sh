#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w38_orig=/scratch/bche/cs433-sft-redesign-e4c296a-w38
w38_supp=/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38
w25=/scratch/bche/cs433-rl-in-budget-w25-22ea1327
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
torchrun=$repo/.venv/bin/torchrun
archive=/scratch/bche/results/checkpoints/rl/rl-dose

export W54_ROOT=$root
export W54_ARCHIVE=$archive
export W54_W38_ORIG=$w38_orig
export W54_W38_SUPP=$w38_supp
export W54_W25=$w25
export NANOCHAT_BASE_DIR=$root/nanochat
export PYTHONPATH="$runner:$repo:$root/shared"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export XDG_CACHE_HOME=$root/cache HF_HOME=$root/hf-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton

test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
