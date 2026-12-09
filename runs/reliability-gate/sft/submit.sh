#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
exec 8>"$root/submit.lock"
flock -n 8
array=0-8%3
name=w34-sft
if [[ $W34_PROFILE == stacked-rl ]]; then
    array=0-5%3
    name=w34-stacked-rl
fi
options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
    -t 01:40:00 --array="$array" --job-name="$name"
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${options[@]}"
    exit
fi
test "$#" -eq 0
test ! -e "$root/job-id"
job=$(sbatch --parsable "${options[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
