#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
scratch=/scratch/bche
marin=$scratch/cs433-marin-integration-9796ab9
final=$scratch/cs433-sft-final-d14-9796ab9
repo=$marin/repo
python=$repo/.venv/bin/python
if [[ -e $runner/jed ]]; then
    repo=$scratch/cs433-fullbudget-pretrain-a5c7c4a/inputs/marin/repo
    python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
else
    test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
fi
export NANOCHAT_BASE_DIR=$root/nanochat PYTHONPATH="$repo:$runner"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
cd "$repo"
