#!/usr/bin/env bash
set -euo pipefail

prior=/scratch/bche/cs433-pretraining-mixture-a5c7c4a
scratch=/scratch/bche/cs433-pretraining-filter-a5c7c4a
runner=$scratch/runner
source "$prior/runner/setup.sh"
export HF_HOME=$scratch/hf-cache UV_CACHE_DIR=$scratch/uv-cache XDG_CACHE_HOME=$scratch/cache
export TORCHINDUCTOR_CACHE_DIR=$scratch/cache/torchinductor TRITON_CACHE_DIR=$scratch/cache/triton
export NANOCHAT_BASE_DIR=$prior/corpus
export HF_HUB_OFFLINE=1

(cd "$runner" && sha256sum -c protocol.sha256)
diff -q "$prior/runner/fingerprints.json" /scratch/bche/cs433-pretraining-factorial-a5c7c4a/runner/fingerprints.json
"$python" "$runner/audit.py" "$NANOCHAT_BASE_DIR/data/finemath" "$runner"
(cd "$runner" && sha256sum audit.json sample.jsonl > audit.sha256)
