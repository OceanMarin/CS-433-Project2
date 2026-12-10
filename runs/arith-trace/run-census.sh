#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phases=(parent tail)
phase=${phases[${SLURM_ARRAY_TASK_ID:?}]}
exec 9>"$root/census/$phase.lock"
flock -n 9
test ! -e "$root/census/$phase.json"
"$python" "$runner/census.py" "$phase" "$root/census/$phase.json"
