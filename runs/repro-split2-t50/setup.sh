#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$runner")
repo=$root/repo
frozen=/scratch/bche/cs433-marin-integration-9796ab9/repo
venv=$frozen/.venv
python=$venv/bin/python
historical=/scratch/bche/cs433-weight-averaging-0d48585-w52
package=/scratch/bche/results/submission/w52-split2-t50-r01
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
export PATH="$venv/bin:$PATH" PYTHONPATH="$repo:$repo/runs/sft-redesign"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
cd "$repo"
