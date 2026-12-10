#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
slots=${1:-0-11}
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    --array="$slots%6" --time=01:35:00 --job-name=w51d-trunk --output="$root/logs/%A_%a.out" \
    --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
[[ ${job%%;*} =~ ^[0-9]+$ ]]
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
