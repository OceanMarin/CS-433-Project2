#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$runner")
marin=/scratch/bche/cs433-marin-integration-9796ab9
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
combo=/scratch/bche/cs433-sft-combo-9796ab9
schedule=/scratch/bche/cs433-sft-schedule-9796ab9
calculator=/scratch/bche/cs433-sft-calculator-9796ab9
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
base_tag=anneal
base_steps=6977
parent_mixture=gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1
tail_mixture=gsm8k:16,mbpp:8,tinygsm:0.125
export NANOCHAT_BASE_DIR=$root/nanochat
export PYTHONPATH="$runner:$repo" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME=$root/cache TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
