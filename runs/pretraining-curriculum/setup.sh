#!/usr/bin/env bash
set -euo pipefail
umask 077

work=/work/cs-433/team_test/bche
scratch=/scratch/bche/cs433-pretraining-curriculum-a5c7c4a
experiment=$scratch/runner
baseline=/scratch/bche/cs433-baseline-a5c7c4a/nanochat
repo=/scratch/bche/cs433-allocation-a5c7c4a/repo
venv=$work/CS433-project-build-your-own-llm/.venv
python=$venv/bin/python

export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export HF_HOME=$scratch/hf-cache UV_CACHE_DIR=$scratch/uv-cache XDG_CACHE_HOME=$scratch/cache
export TORCHINDUCTOR_CACHE_DIR=$scratch/cache/torchinductor TRITON_CACHE_DIR=$scratch/cache/triton
export PYTHONPATH=$repo

cd "$repo"
[[ $(git rev-parse --short HEAD) == a5c7c4a ]]
git diff --quiet HEAD -- . ':(exclude)scripts/chat_sft.py'
sha256sum -c "$work/allocation-refine-a5c7c4a/inputs.sha256"
git diff -- scripts/chat_sft.py | cmp - "$work/allocation-sweep-a5c7c4a/fixed-sft.patch"
