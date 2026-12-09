#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${FULLBUDGET_ROOT:-/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a}
work=/work/cs-433/team_test/bche
marin=${FULLBUDGET_MARIN_ROOT:-/scratch/bche/cs433-marin-integration-9796ab9}
repo=$marin/repo
corpus=$root/corpus
historical=${FULLBUDGET_HISTORICAL_ROOT:-/scratch/bche/cs433-pretraining-mixture-a5c7c4a/corpus}
export FULLBUDGET_MARIN_ROOT=$marin FULLBUDGET_HISTORICAL_ROOT=$historical
python=$work/CS433-project-build-your-own-llm/.venv/bin/python
config=$runner/configs/data/fullbudget-pretrain.json
mixture=$runner/configs/mixtures/fullbudget-pretrain.json
sft_mixture=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5
export HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache UV_CACHE_DIR=$root/uv-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
export OMP_NUM_THREADS=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$repo

cd "$repo"
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
test -x "$python"
