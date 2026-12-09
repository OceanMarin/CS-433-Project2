#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
marin=/scratch/bche/cs433-marin-integration-9796ab9
schedule=/scratch/bche/cs433-sft-schedule-9796ab9
control=/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9
base=/scratch/bche/results/checkpoints/full-budget/pre6977_sft417/base
calculator=/scratch/bche/cs433-sft-calculator-9796ab9
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
export NANOCHAT_BASE_DIR=$root/nanochat
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo"
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
