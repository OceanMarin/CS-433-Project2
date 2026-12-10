#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$root/preflight.ok"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
common=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G)
action=${1:-check}
[[ $action == check || $action == submit ]]
for arm in saved strict cross; do
    extra=(--array=0-5%3)
    time=00:35:00
    if [[ $arm == strict ]]; then time=01:15:00; fi
    if [[ $arm == cross ]]; then extra=(); fi
    options=("${common[@]}" "${extra[@]}" --time="$time" --job-name=w41-"$arm"
             --output="$root/logs/$arm-%j.out" --error="$root/logs/$arm-%j.err"
             --wrap="bash $runner/run.sh $arm")
    if [[ $action == check ]]; then
        sbatch --test-only "${options[@]}"
    else
        test ! -e "$root/$arm.job-id"
        job=$(sbatch --parsable "${options[@]}")
        [[ ${job%%;*} =~ ^[0-9]+$ ]]
        printf '%s\n' "${job%%;*}" > "$root/$arm.job-id"
        printf '%s %s\n' "$arm" "${job%%;*}"
    fi
done
