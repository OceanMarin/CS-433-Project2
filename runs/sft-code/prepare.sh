#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export CUDA_VISIBLE_DEVICES=""
"$python" -m scripts.prepare_data --config "$runner/data.json" --num-workers "${SLURM_CPUS_PER_TASK:-4}"
sha256sum "$NANOCHAT_BASE_DIR"/task_data/ise-uiuc--Magicoder-OSS-Instruct-75K/default/train/*.parquet > "$root/catalog-sha256.txt"
