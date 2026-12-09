#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
w24=/scratch/bche/cs433-pretrain-data-budget-w24-8228aa97
repo=$w2/inputs/marin/repo
python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
export NANOCHAT_BASE_DIR=$runner/whole-corpus
export PYTHONPATH=$repo:$runner PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export W29_W24_REFERENCE=$w24/audit/w2.json
mkdir -p "$NANOCHAT_BASE_DIR"
ln -sT "$w24/audit/data" "$NANOCHAT_BASE_DIR/data" 2>/dev/null || test "$(readlink "$NANOCHAT_BASE_DIR/data")" = "$w24/audit/data"
ln -sT "$w2/corpus/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer" 2>/dev/null || test "$(readlink "$NANOCHAT_BASE_DIR/tokenizer")" = "$w2/corpus/tokenizer"
cd "$repo"
pids=()
for rank in 0 1 2 3; do
    "$python" "$runner/audit_whole.py" "$rank" 4096 "$runner/whole-rank-$rank.json" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
"$python" "$runner/audit_whole.py" merge "$runner"
