#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
export NANOCHAT_BASE_DIR=$scratch/corpus
mkdir -p "$NANOCHAT_BASE_DIR/data" "$experiment/manifests"
for item in data/fineweb data/sft tokenizer; do
    ln -sTfn -- "$baseline/$item" "$NANOCHAT_BASE_DIR/$item"
done

"$python" -m scripts.prepare_data --config "$experiment/data.json" \
    --only finemath,codeparrot --num-workers "${SLURM_CPUS_PER_TASK:-8}"

"$python" "$experiment/verify.py" inputs "$NANOCHAT_BASE_DIR" "$experiment"
