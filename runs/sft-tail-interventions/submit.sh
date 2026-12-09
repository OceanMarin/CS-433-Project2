#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
exec 8>"$root/submit.lock"
flock -n 8
test ! -e "$root/job-id"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 01:05:00 --array=0-11%4 --job-name=w20-tail \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
