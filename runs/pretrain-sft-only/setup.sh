#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
marin=/scratch/bche/cs433-marin-integration-9796ab9
final=/scratch/bche/cs433-sft-final-d14-9796ab9
strict=/scratch/bche/cs433-deterministic-training-621a6aed/runner/adapter.py
corpus=$w2/corpus
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
steps=4737
arms=(control retain targeted)
base_seeds=(42 123)
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$runner:$repo:$root/shared"
export XDG_CACHE_HOME=$root/cache HF_HOME=$root/cache/huggingface
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
test -x "$python"
cd "$repo"
