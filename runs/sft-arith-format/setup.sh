#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
marin=/scratch/bche/cs433-marin-integration-9796ab9
combo=/scratch/bche/cs433-sft-combo-9796ab9
final=/scratch/bche/cs433-sft-final-d14-9796ab9
w20=/scratch/bche/cs433-sft-tail-w20-24da165
control=/scratch/bche/cs433-base-selection-9796ab9/d14
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONPATH="$repo:$root/shared:$runner"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
