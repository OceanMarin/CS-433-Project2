#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8

common=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1)
screen_opts=(-c8 --mem=40G -t 01:40:00 --array=0-8%6 --job-name=w46-screen
    --output="$root/logs/screen-%A_%a.log" --wrap="bash $runner/run.sh screen")
gate_opts=(-c2 --mem=8G -t 00:05:00 --job-name=w46-gate
    --output="$root/logs/gate-%j.log" --wrap="bash $runner/run.sh gate")
extend_opts=(-c8 --mem=40G -t 01:40:00 --array=0-8%6 --job-name=w46-extend
    --output="$root/logs/extend-%A_%a.log" --wrap="bash $runner/run.sh extend")

if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${common[@]}" "${screen_opts[@]}"
    sbatch --test-only "${common[@]}" "${gate_opts[@]}"
    sbatch --test-only "${common[@]}" "${extend_opts[@]}"
    exit
fi
test "$#" -eq 0

submit() {
    local slot=$1 job
    shift
    local receipt=$root/$slot-job-id
    if [[ ! -s $receipt ]]; then
        sbatch --test-only "${common[@]}" "$@" >&2
        job=$(sbatch --parsable "${common[@]}" "$@")
        [[ ${job%%;*} =~ ^[0-9]+$ ]]
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    cat "$receipt"
}

screen=$(submit screen "${screen_opts[@]}")
printf 'screen %s\n' "$screen"

gate=$(submit gate "${gate_opts[@]}" --dependency="afterok:$screen" --kill-on-invalid-dep=yes)
printf 'gate %s\n' "$gate"

extend=$(submit extend "${extend_opts[@]}" --dependency="afterok:$gate" --kill-on-invalid-dep=yes)
printf 'extend %s\n' "$extend"
