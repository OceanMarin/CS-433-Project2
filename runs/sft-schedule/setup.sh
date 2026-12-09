#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$runner")
marin=/scratch/bche/cs433-marin-integration-9796ab9
archived=/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9
ablation=/scratch/bche/cs433-sft-ablation-9796ab9
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
base_tag=pre6977_sft417
base=/scratch/bche/results/checkpoints/full-budget/$base_tag/base
export NANOCHAT_BASE_DIR=$root/nanochat
export PYTHONPATH=$repo PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME=$root/cache TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
