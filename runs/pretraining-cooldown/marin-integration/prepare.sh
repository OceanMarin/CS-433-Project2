#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

cached=/scratch/bche/cs433-baseline-a5c7c4a/nanochat/data/sft
mkdir -p "$NANOCHAT_BASE_DIR/data/sft"
for name in gsm8k mbpp; do
    target=$NANOCHAT_BASE_DIR/data/sft/$name
    ln -sT "$cached/$name" "$target" 2>/dev/null || test "$(readlink "$target")" = "$cached/$name"
done
"$venv/bin/python" -m scripts.prepare_data --config "$root/sft-study.json" \
    --only tinygsm,metamathqa --num-workers "${SLURM_CPUS_PER_TASK:-8}"
"$venv/bin/python" "$root/verify.py" inputs "$root"
