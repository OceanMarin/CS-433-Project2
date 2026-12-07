#!/usr/bin/env bash
set -euo pipefail
umask 077

root=/scratch/bche/cs433-marin-integration-9796ab9
work=/work/cs-433/team_test/bche
repo=$root/repo
venv=$work/CS433-project-build-your-own-llm/.venv
shared=/scratch/bche/results/checkpoints/bche_fm40_cp40_cd25_pre2457
reference=/scratch/bche/results/checkpoints/refinement/pre2394_sft210/base
commit=9796ab994331a7eabc27792091aedb5c76e2dd2d
mixture=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5
export NANOCHAT_BASE_DIR=$root/nanochat
export HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache UV_CACHE_DIR=$root/uv-cache
export TORCHINDUCTOR_CACHE_DIR=$root/cache/torchinductor TRITON_CACHE_DIR=$root/cache/triton
export OMP_NUM_THREADS=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export NITERS=1120 EXTRA='--max-seq-len 192'

cd "$repo"
test "$(cat "$root/team-commit")" = "$commit"
test "$(readlink .venv)" = "$venv"
