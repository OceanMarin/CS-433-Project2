#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
w10=/scratch/bche/cs433-pretrain-selection-b151a71
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
repo=$w2/inputs/marin/repo
python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
export PYTHONPATH="$repo" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NANOCHAT_BASE_DIR=$root/replay
mkdir -p "$NANOCHAT_BASE_DIR"
ln -sT "$w10/corpus/raw" "$NANOCHAT_BASE_DIR/raw" 2>/dev/null || \
    test "$(readlink "$NANOCHAT_BASE_DIR/raw")" = "$w10/corpus/raw"
cd "$repo"
"$python" "$runner/audit_overlap.py" "$w10/corpus/data/fineweb_selection_rule" "$repo/data/val" \
    "$NANOCHAT_BASE_DIR/contamination.json" "${SLURM_CPUS_PER_TASK:-12}"
"$python" "$runner/rule_replay.py" --selector "$root/w10/select.py" --config "$root/w10/pretrain-selection.json" \
    --protected "$runner/protected.json" --w10-receipt "$root/w10/selection.json" \
    --output "$NANOCHAT_BASE_DIR" --workers "${SLURM_CPUS_PER_TASK:-12}"
sha256sum "$w10/selection/rule.keys" "$NANOCHAT_BASE_DIR/rule.keys" > "$NANOCHAT_BASE_DIR/rule-keys.sha256"
cmp "$w10/selection/rule.keys" "$NANOCHAT_BASE_DIR/rule.keys"
