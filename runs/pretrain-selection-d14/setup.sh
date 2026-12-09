#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
w10=/scratch/bche/cs433-pretrain-selection-b151a71
check=/scratch/bche/cs433-pretrain-d14-check-e7eaaba
final=/scratch/bche/cs433-sft-final-d14-9796ab9
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
corpus=$root/corpus
steps=4737
arms=(rule-s42 rule-s123)
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$runner:$repo:$root/shared"
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
test -x "$python"
cd "$repo"
