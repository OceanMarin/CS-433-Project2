#!/usr/bin/env bash
set -euo pipefail
seeds=(1 2 42)
arms=(a b c d)
index=${SLURM_ARRAY_TASK_ID:?}
exec bash "$(dirname "$0")/run.sh" "${seeds[index / 4]}" "${arms[index % 4]}"
