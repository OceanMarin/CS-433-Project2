#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$runner")
marin=/scratch/bche/cs433-marin-integration-9796ab9
original=/scratch/bche/cs433-fullbudget-sl192-9796ab9
repo=$marin/repo
venv=$repo/.venv
base=/scratch/bche/results/checkpoints/full-budget/pre6977_sft417/base
mixture=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5
export NANOCHAT_BASE_DIR=$root/nanochat
export HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache UV_CACHE_DIR=$root/uv-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
export OMP_NUM_THREADS=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 NITERS=1120
export PYTHONPATH=$repo
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
