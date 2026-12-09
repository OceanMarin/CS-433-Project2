#!/usr/bin/env bash
set -euo pipefail
umask 077

work=/work/cs-433/team_test/bche
index=$work/pretraining-cooldown-a5c7c4a
scratch=/scratch/bche/cs433-pretraining-cooldown-a5c7c4a
experiment=$scratch/runner
historical=/scratch/bche/cs433-pretraining-mixture-a5c7c4a
archive=/scratch/bche/results/checkpoints/refinement/pre2457_sft147
repo=/scratch/bche/cs433-allocation-a5c7c4a/repo
python=$work/CS433-project-build-your-own-llm/.venv/bin/python

export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export HF_HOME=$scratch/hf-cache UV_CACHE_DIR=$scratch/uv-cache XDG_CACHE_HOME=$scratch/cache
export TORCHINDUCTOR_CACHE_DIR=$scratch/cache/torchinductor TRITON_CACHE_DIR=$scratch/cache/triton
export PYTHONPATH=$repo HF_HUB_OFFLINE=1

cd "$repo"
[[ $(git rev-parse --short HEAD) == a5c7c4a ]]
git diff --quiet HEAD -- . ':(exclude)scripts/chat_sft.py'
sha256sum -c "$work/allocation-refine-a5c7c4a/inputs.sha256"
git diff -- scripts/chat_sft.py | cmp - "$work/allocation-sweep-a5c7c4a/fixed-sft.patch"
