#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "$0")" && pwd)
source "$runner/setup.sh"
test ! -e "$runner/raw-job-id"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 00:20:00 --job-name=sft-raw --output="$runner/raw-%j.out" --error="$runner/raw-%j.err" \
    --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$runner/raw-job-id"
