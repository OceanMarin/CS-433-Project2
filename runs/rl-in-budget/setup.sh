#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$runner")
parent=/scratch/bche/cs433-sft-final-d14-9796ab9
scout=/scratch/bche/cs433-rl-scout-f9839b8
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
python=$repo/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONPATH=$repo:$parent/shared
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$repo"
sha256sum --quiet -c "$runner/frozen.sha256"
