#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
full=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
control=/scratch/bche/cs433-fullbudget-sl192-seeds-9796ab9
control_base=/scratch/bche/results/checkpoints/full-budget/pre6977_sft417/base
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
base=$root/nanochat/base_checkpoints/d12
mix=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5
export PYTHONPATH=$full/seed-study/runner:$repo NITERS=1120 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
cd "$repo"
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
