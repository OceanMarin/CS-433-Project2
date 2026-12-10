#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w34=/scratch/bche/cs433-reliability-gate-stacked-157b9025
final=/scratch/bche/cs433-sft-final-d14-9796ab9
w27=/scratch/bche/cs433-deterministic-training-621a6aed
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
export PYTHONPATH="$repo:$runner:$w34/shared"
export NANOCHAT_BASE_DIR=$root/nanochat
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export TORCHINDUCTOR_CACHE_DIR=$root/cache/inductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
