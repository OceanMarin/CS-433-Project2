#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
mode=$1
case "$mode" in
    average) options=(--array=0-2%1 -t 00:30:00) ;;
    probe) options=(-t 00:35:00) ;;
    *) exit 2 ;;
esac
receipt=$root/$mode-job-id
test ! -e "$receipt"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=32G \
    "${options[@]}" --job-name="w22-$mode" --output="$root/logs/%j.out" \
    --error="$root/logs/%j.err" --wrap="bash $runner/run.sh $mode")
printf '%s\n' "${job%%;*}" | tee "$receipt"
