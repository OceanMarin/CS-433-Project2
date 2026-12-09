#!/usr/bin/env bash
set -euo pipefail
seeds=(1 2 42)
tails=(50 25)
index=${SLURM_ARRAY_TASK_ID:?}
exec bash "$(dirname "$0")/run.sh" "${seeds[index % 3]}" "${tails[index / 3]}"
