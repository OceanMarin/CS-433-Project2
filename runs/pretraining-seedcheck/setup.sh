#!/usr/bin/env bash
set -euo pipefail
umask 077

work=/work/cs-433/team_test/bche
index=$work/pretraining-seedcheck-a5c7c4a
scratch=/scratch/bche/cs433-pretraining-seedcheck-a5c7c4a
experiment=$scratch/runner
mixture=/scratch/bche/cs433-pretraining-mixture-a5c7c4a
factorial=/scratch/bche/cs433-pretraining-factorial-a5c7c4a
repo=/scratch/bche/cs433-allocation-a5c7c4a/repo
python=$work/CS433-project-build-your-own-llm/.venv/bin/python
seed=123

export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export HF_HOME=$scratch/hf-cache UV_CACHE_DIR=$scratch/uv-cache XDG_CACHE_HOME=$scratch/cache
export TORCHINDUCTOR_CACHE_DIR=$scratch/cache/torchinductor TRITON_CACHE_DIR=$scratch/cache/triton
export PYTHONPATH=$repo HF_HUB_OFFLINE=1

cd "$repo"
[[ $(git rev-parse HEAD) == a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0 ]]
git diff --quiet HEAD -- . ':(exclude)scripts/chat_sft.py'
sha256sum -c "$work/allocation-refine-a5c7c4a/inputs.sha256"
git diff -- scripts/chat_sft.py | cmp - "$work/allocation-sweep-a5c7c4a/fixed-sft.patch"
