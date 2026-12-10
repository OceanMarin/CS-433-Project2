#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w50=/scratch/bche/cs433-s123-push-d88fbf3-w50
w42=/scratch/bche/cs433-stack512-confirm-w42-bfcd01
w41=/scratch/bche/cs433-weight-averaging-6a85a28-w41
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
torchrun=$repo/.venv/bin/torchrun
export W50B_W50=$w50 W50B_W42=$w42 W50B_W41=$w41
export W50_W38=/scratch/bche/cs433-sft-redesign-stacked-e4c296a-w38
export W50_W44=/scratch/bche/cs433-magicoder-confirm-6a85a28-w44
export W50_ARCHIVE=/scratch/bche/results/checkpoints/sft/s123-push-w50b
export PYTHONPATH="$runner:$repo:$root/shared"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export XDG_CACHE_HOME=$root/cache HF_HOME=$root/hf-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
