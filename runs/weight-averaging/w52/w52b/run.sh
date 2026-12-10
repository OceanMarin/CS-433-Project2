#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
slot=$SLURM_ARRAY_TASK_ID
exec 9>"$root/runs/$slot.lock"
flock -n 9
"$python" "$runner/experiment.py" "$root" run "$slot"
