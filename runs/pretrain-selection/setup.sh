#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
marin=/scratch/bche/cs433-marin-integration-9796ab9
combo=/scratch/bche/cs433-sft-combo-9796ab9
schedule=/scratch/bche/cs433-sft-schedule-9796ab9
reference=/scratch/bche/results/checkpoints/full-budget/pre6977_sft417/base
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
corpus=$root/corpus
arms=(rule model)
export PYTHONPATH=$repo:$runner HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$root/cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
