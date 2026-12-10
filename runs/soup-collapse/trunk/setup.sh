#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
w41=$scratch/cs433-weight-averaging-6a85a28-w41
w41b=${w41}b
w42=$scratch/cs433-stack512-confirm-w42-bfcd01
w38=$scratch/cs433-sft-redesign-e4c296a-w38
audit=$scratch/cs433-soup-collapse-w51
repo=$scratch/cs433-marin-integration-9796ab9/repo
python=$repo/.venv/bin/python
torchrun=$repo/.venv/bin/torchrun
archive=$scratch/results/checkpoints/sft/weight-averaging
export PYTHONPATH="$runner:$repo:$w41b/runner:$w41/runner:$w42/shared:$audit/runner"
export NANOCHAT_BASE_DIR=$root/nanochat W38_ROOT=$root W38_PARENT_SEQUENCE=512
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export XDG_CACHE_HOME=$root/cache TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
cd "$repo"
