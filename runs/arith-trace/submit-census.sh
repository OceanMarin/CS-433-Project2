#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$runner/jed"
opts=(--account=cs-433 --qos=academic --partition=academic --cpus-per-task=2 --mem=10G --time=02:00:00
      --job-name=w40-census --array=0-1 --output="$root/logs/census-%A_%a.log"
      --wrap="bash '$runner/run-census.sh'")
if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${opts[@]}"
else
    sbatch --parsable "${opts[@]}" | tee "$root/census-job-id"
fi
