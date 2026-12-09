#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$root/prepared"
exec 8>"$root/submit.lock"
flock -n 8
test ! -e "$root/train-job-id"
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
      -t 00:55:00 --array=0-5%2 --job-name=rl-in-budget-w25
      --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err"
      --wrap="bash $runner/array.sh")
if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${args[@]}"
    exit
fi
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/train-job-id"
