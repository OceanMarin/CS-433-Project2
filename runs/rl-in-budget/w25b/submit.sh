#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
exec 8>"$root/submit.lock"
flock -n 8
test ! -e "$root/train-job-id"
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
      -t 04:00:00 --array=0-5%3 --job-name=rl-in-budget-w25b
      --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err"
      --wrap="bash $runner/run.sh")
if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${args[@]}"
    exit
fi
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/train-job-id"
