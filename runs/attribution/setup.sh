#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
marin=/scratch/bche/cs433-marin-integration-9796ab9
repo=$marin/repo
venv=$repo/.venv
python=$venv/bin/python
final=/scratch/bche/cs433-sft-final-d14-9796ab9
w25=/scratch/bche/cs433-rl-in-budget-w25-22ea1327
scout=/scratch/bche/cs433-rl-scout-f9839b8
w28b=/scratch/bche/cs433-sft-parent-d14b-w28b
w17=/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e/a
w2base=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14
w21=/scratch/bche/cs433-pretrain-anneal-d14-24da165
pair=w17
bases=(w2 a)
if [[ -f $runner/base-weights.sha256 ]]; then
    pair=w21
    bases=(control math60)
fi
export PYTHONPATH="$repo:$final/shared:$runner"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
