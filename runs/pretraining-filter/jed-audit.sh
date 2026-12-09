#!/usr/bin/env bash
set -euo pipefail
umask 077

root=/scratch/bche/cs433-pretraining-filter-a5c7c4a
runner=$root/runner
repo=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm
python=$repo/.venv/bin/python

[[ $(git -C "$repo" rev-parse HEAD) == a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0 ]]
git -C "$repo" diff --quiet HEAD -- nanochat/tokenizer.py nanochat/common.py
export PYTHONPATH=$repo NANOCHAT_BASE_DIR=$root/corpus HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/hf-cache XDG_CACHE_HOME=$root/cache

(cd "$runner" && sha256sum -c protocol.sha256)
(cd "$root" && sha256sum -c runner/kuma-inputs.sha256)
"$python" "$runner/audit.py" "$NANOCHAT_BASE_DIR/data/finemath" "$runner"
(cd "$runner" && sha256sum audit.json sample.jsonl > audit.sha256)
