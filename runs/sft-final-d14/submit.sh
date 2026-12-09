#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
exec 8>"$root/submit.lock"
flock -n 8
mode=${1:-singles}
case "$mode" in
    singles) array=0-8%4; receipt=$root/singles-job-id ;;
    combine)
        arm=$("$python" "$runner/report.py" select "$root")
        [[ $arm == pm || $arm == pt || $arm == mt || $arm == pmt ]]
        array=0-2%3
        receipt=$root/combined-job-id
        printf '%s\n' "$arm" > "$root/combined-arm"
        ;;
    *) exit 2 ;;
esac
test ! -e "$receipt"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 01:05:00 --array="$array" --job-name="sft-final-$mode" \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh $mode")
printf '%s\n' "${job%%;*}" | tee "$receipt"
