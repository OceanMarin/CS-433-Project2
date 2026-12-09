#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export CUDA_VISIBLE_DEVICES=""
"$python" -m scripts.prepare_data --config "$runner/data.json" --num-workers "${SLURM_CPUS_PER_TASK:-4}"
"$python" "$runner/dose.py" "$previous/nanochat" "$NANOCHAT_BASE_DIR" > "$root/dose.json.tmp"
mv "$root/dose.json.tmp" "$root/dose.json"
