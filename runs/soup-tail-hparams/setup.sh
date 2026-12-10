#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
w38_orig=$scratch/cs433-sft-redesign-e4c296a-w38
w38=$scratch/cs433-sft-redesign-stacked-e4c296a-w38
w50=$scratch/cs433-s123-push-d88fbf3-w50
marin=$scratch/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
torchrun=$repo/.venv/bin/torchrun
archive=$scratch/results/checkpoints/sft/soup-tail-hparams
export W57_W38_ORIG=$w38_orig W57_W38=$w38 W57_W50=$w50 W57_ARCHIVE=$archive
export W50_W38=$w38 W50_W44=$scratch/cs433-magicoder-confirm-6a85a28-w44 W50_ARCHIVE=$archive
export NANOCHAT_BASE_DIR=$root/nanochat W38_ROOT=$root W38_PARENT_SEQUENCE=512
export PYTHONPATH="$runner:$repo:$root/shared"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export XDG_CACHE_HOME=$root/cache HF_HOME=$root/hf-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
