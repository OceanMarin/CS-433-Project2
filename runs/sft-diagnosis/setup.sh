#!/usr/bin/env bash
set -euo pipefail
umask 077
archive=/scratch/bche/cs433-marin-integration-9796ab9
commit=9796ab994331a7eabc27792091aedb5c76e2dd2d
test "$(cat "$archive/team-commit")" = "$commit"
repo=$archive/repo
python=$repo/.venv/bin/python
export PYTHONPATH="$repo"
export NANOCHAT_BASE_DIR=$archive/nanochat
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
cd "$repo"
