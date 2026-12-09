#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
read -r arm seed _ < <("$python" "$runner/report.py" parameters "$root" "$SLURM_ARRAY_TASK_ID")
tail=$arm-s$seed
exec 9>"$root/$tail.lock"
flock -n 9
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
sha256sum --quiet -c "$runner/source.sha256"
sha256sum --quiet -c "$runner/rl-frozen.sha256"
"$python" "$runner/verify_rl.py" recovery-check "$root" "$SLURM_ARRAY_TASK_ID"
nvidia-smi --query-gpu=name,driver_version --format=csv
echo "W34 RL-only recovery from saved $tail tail-25 in default mode"
source "$runner/rl.sh"
