#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export NANOCHAT_BASE_DIR=$root/magicoder-audit
mkdir -p "$NANOCHAT_BASE_DIR/task_data"
cache=ise-uiuc--Magicoder-OSS-Instruct-75K
raw=/scratch/bche/cs433-sft-code-9796ab9/nanochat/task_data/$cache
test -s "$raw/default/train/manifest.json"
ln -sT "$raw" "$NANOCHAT_BASE_DIR/task_data/$cache"
ln -sT "$corpus/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
"$python" -m scripts.prepare_data --config "$runner/magicoder.json" --only magicoder --num-workers 2
PYTHONPATH="$runner:$PYTHONPATH" "$python" -c '
import json
import sys
from pathlib import Path
from audit import census, get_tokenizer
path = Path(sys.argv[1])
print(json.dumps({"source": "magicoder", **census(get_tokenizer(), path, "magicoder")}))
' "$NANOCHAT_BASE_DIR/data/sft/magicoder/train.jsonl" > "$root/magicoder-census.jsonl"
sha256sum "$runner/"{magicoder.json,audit-magicoder.sh,audit.py} "$raw/default/train/"* \
    "$NANOCHAT_BASE_DIR/data/sft/magicoder/manifest.json" > "$root/magicoder-audit.sha256"
