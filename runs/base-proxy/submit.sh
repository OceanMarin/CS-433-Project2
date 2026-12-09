#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c4 --mem=20G -t 01:30:00
      --array=0-1 --job-name=w30-base-proxy --output="$root/logs/proxy-%A_%a.log"
      --wrap="bash $runner/run.sh")
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
