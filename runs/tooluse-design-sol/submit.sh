#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phase=${1:?Specify parents or tails}
case "$phase" in parents) limit=02:30:00 ;; tails) limit=01:30:00 ;; *) exit 2 ;; esac
test -s "$root/preflight.json"
checksum=$root/source.sha256
if [[ -f $runner/source.sha256 ]]; then checksum=$runner/source.sha256; fi
sha256sum --quiet -c "$checksum"
exec 8>"$root/submit.lock"
flock -n 8
options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
    -t "$limit" --array=0-5%3 --job-name="w46-$phase"
    --output="$root/logs/$phase-%A_%a.out" --error="$root/logs/$phase-%A_%a.err"
    --wrap="bash $runner/run.sh $phase")
if [[ $phase == tails ]]; then
    read -r parent_job < "$root/parents.job-id"
    [[ $parent_job =~ ^[0-9]+$ ]]
    options+=(--dependency="afterok:$parent_job" --kill-on-invalid-dep=yes)
fi
if [[ ${2:-} == --test-only ]]; then
    sbatch --test-only "${options[@]}"
    exit
fi
test "$#" -eq 1
test ! -e "$root/$phase.job-id"
job=$(sbatch --parsable "${options[@]}")
[[ ${job%%;*} =~ ^[0-9]+$ ]]
printf '%s\n' "${job%%;*}" | tee "$root/$phase.job-id"
