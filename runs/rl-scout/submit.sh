#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$root/submit.lock"
flock -n 8
test ! -e "$root/prep-job-id"
test ! -e "$root/train-job-id"
prep=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 00:45:00 --job-name=rl-scout-prep --output="$root/logs/prep_%j.out" \
    --error="$root/logs/prep_%j.err" --wrap="bash $runner/prepare.sh")
prep=${prep%%;*}
printf '%s\n' "$prep" | tee "$root/prep-job-id"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    --dependency="afterok:$prep" --kill-on-invalid-dep=yes -t 12:00:00 --array='0-11%4' --job-name=rl-scout-w14 \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/array.sh")
printf '%s\n' "${job%%;*}" | tee "$root/train-job-id"
