#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
archive=/scratch/bche/cs433-marin-integration-9796ab9
commit=9796ab994331a7eabc27792091aedb5c76e2dd2d
base_tag=bche_fm40_cp40_cd25_pre2457
base=/scratch/bche/results/checkpoints/$base_tag
repo=$archive/repo
venv=$repo/.venv
python=$venv/bin/python
test "$(cat "$archive/team-commit")" = "$commit"
export NANOCHAT_BASE_DIR=$root/nanochat
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo"
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
cd "$repo"
