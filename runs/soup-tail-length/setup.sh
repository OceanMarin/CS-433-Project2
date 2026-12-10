#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w38_original=/scratch/bche/cs433-sft-redesign-e4c296a-w38
w41b=/scratch/bche/cs433-weight-averaging-6a85a28-w41b
w42=/scratch/bche/cs433-stack512-confirm-w42-bfcd01
w44=/scratch/bche/cs433-magicoder-confirm-6a85a28-w44
w50=/scratch/bche/cs433-s123-push-d88fbf3-w50
w51=/scratch/bche/cs433-weight-averaging-6a85a28-w51
w51b=/scratch/bche/cs433-weight-averaging-6a85a28-w51b
w52=/scratch/bche/cs433-weight-averaging-0d48585-w52
w52b=/scratch/bche/cs433-weight-averaging-0d48585-w52b
w58=/scratch/bche/cs433-soup-parent-recipe-9796ab9
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
torchrun=$repo/.venv/bin/torchrun
archive=/scratch/bche/results/checkpoints/sft/soup-tail-length
export W59_W38=$w38_original W59_W41B=$w41b W59_W42=$w42 W59_W44=$w44 W59_W50=$w50
export W59_W51=$w51 W59_W51B=$w51b W59_W52=$w52 W59_W52B=$w52b W59_W58=$w58 W59_ARCHIVE=$archive
export NANOCHAT_BASE_DIR=$root/nanochat
export PYTHONPATH="$runner:$repo:$root/shared"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
export XDG_CACHE_HOME=$root/cache HF_HOME=$root/hf-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
