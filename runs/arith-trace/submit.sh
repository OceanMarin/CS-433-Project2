#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
opts=(--account=cs-433 --qos=academic --partition=l40s --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=00:25:00
      --job-name=w40-trace --array="${W40_ARRAY:-0-25%4}" --output="$root/logs/trace-%A_%a.log"
      --wrap="bash '$runner/run.sh'")
if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${opts[@]}"
else
    sbatch --parsable "${opts[@]}" | tee "$root/${W40_RECEIPT:-trace-job-id}"
fi
