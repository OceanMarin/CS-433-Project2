#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
w52=$scratch/cs433-weight-averaging-0d48585-w52
w51=$scratch/cs433-weight-averaging-6a85a28-w51
w41=$scratch/cs433-weight-averaging-6a85a28-w41
w41b="${w41}b"
w42=$scratch/cs433-stack512-confirm-w42-bfcd01
w38=$scratch/cs433-sft-redesign-e4c296a-w38
marin=$scratch/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
archive=$scratch/results/checkpoints/sft/weight-averaging-w52b
export W52_W42=$w42 W52_ARCHIVE=$archive W52_W38=$w38 W52_REFERENCE=$w52 W51_REFERENCE=$w51
export PYTHONPATH="$runner:$repo:$w41b/runner:$w41/runner:$w42/shared"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
