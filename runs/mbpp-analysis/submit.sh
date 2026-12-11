#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
test ! -e "$root/job-id"
opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G
      -t 00:25:00 --job-name=w60-mbpp --output="$root/logs/diagnose-%j.log"
      --wrap="bash $runner/run.sh")
sbatch --test-only "${opts[@]}"
job=$(sbatch --parsable "${opts[@]}")
[[ ${job%%;*} =~ ^[0-9]+$ ]]
printf '%s\n' "${job%%;*}" > "$root/job-id"
printf 'diagnose %s\n' "${job%%;*}"
