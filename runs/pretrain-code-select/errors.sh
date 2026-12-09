#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
repo=$w2/inputs/marin/repo
python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/corpus
export PYTHONPATH=$repo:$runner PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
transfer=$HOME/.cs433-transfer/$(basename "$root")
cd "$repo"
"$python" "$runner/mbpp_errors.py" "$transfer/predictions" "$transfer/mbpp-errors.json.tmp" \
    --workers "${SLURM_CPUS_PER_TASK:-4}"
mv -T "$transfer/mbpp-errors.json.tmp" "$transfer/mbpp-errors.json"
