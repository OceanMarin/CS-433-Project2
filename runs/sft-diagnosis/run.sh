#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "$0")" && pwd)
source "$runner/setup.sh"
nvidia-smi --query-gpu=name,driver_version --format=csv
"$python" "$runner/raw.py" --output "$runner/raw.jsonl" \
    --reference "$archive/nanochat/results/cd25_outputs.jsonl"
