#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$runner")
parent=/scratch/bche/cs433-sft-final-d14-9796ab9
scout=/scratch/bche/cs433-rl-scout-f9839b8
w25=/scratch/bche/cs433-rl-in-budget-w25-22ea1327
part1=/scratch/bche/cs433-rl-in-budget-w25b-a71e30b4
w28b=/scratch/bche/cs433-sft-parent-d14b-w28b
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
python=$repo/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONPATH=$part1/runner:$w25/runner:$repo:$parent/shared
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
cd "$repo"
sha256sum --quiet -c "$w25/runner/frozen.sha256"
test -s "$part1/preflight.json"
