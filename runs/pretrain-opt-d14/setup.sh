#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
w10b=/scratch/bche/cs433-pretrain-selection-d14-aa54e4a
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
venv=$repo/.venv
python=$venv/bin/python
corpus=$w2/corpus
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$runner:$repo:$root/shared"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$repo/../team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
if [[ -n ${W19_ARM:-} ]]; then
    arms=("$W19_ARM")
    steps=$("$python" "$runner/verify.py" step "$root" "$W19_ARM")
fi
