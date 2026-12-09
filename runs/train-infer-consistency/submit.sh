#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
exec 8>"$root/submit.lock"
flock -n 8
opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G)
if [[ ! -e "$root/probe-job-id" ]]; then
    job=$(sbatch --parsable "${opts[@]}" -t 00:30:00 --job-name=w36-probe \
        --output="$root/logs/%j.out" --error="$root/logs/%j.err" --wrap="bash $runner/run-probe.sh")
    printf '%s\n' "${job%%;*}" | tee "$root/probe-job-id"
fi
if [[ ! -e "$root/job-id" ]]; then
    probe=$(cat "$root/probe-job-id")
    job=$(sbatch --parsable "${opts[@]}" -t 00:40:00 --array=0-8%4 --job-name=w36-tail \
        --dependency="afterok:$probe" --kill-on-invalid-dep=yes \
        --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
    printf '%s\n' "${job%%;*}" | tee "$root/job-id"
fi
