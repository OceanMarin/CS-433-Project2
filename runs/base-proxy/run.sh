#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [[ ${1:-} == single ]]; then
    shift
    exec "$python" "$runner/proxy.py" --probes "$root/probes.json" --suite "$suite" --tokenizer "$tokenizer" single "$@"
fi
exec "$python" "$runner/proxy.py" --probes "$root/probes.json" --suite "$suite" --tokenizer "$tokenizer" \
    batch "$root/inventory.json" "$root/scores" "$SLURM_ARRAY_TASK_ID"
