#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w41=/scratch/bche/cs433-weight-averaging-6a85a28-w41
w42=/scratch/bche/cs433-stack512-confirm-w42-bfcd01
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
torchrun=$repo/.venv/bin/torchrun
archive=/scratch/bche/results/checkpoints/sft/weight-averaging
export PYTHONPATH="$runner:$repo:$w41/runner:$w42/shared"
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
