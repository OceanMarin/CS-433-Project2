#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8

submit() {
    local stage=$1 range=$2 gpus=$3 cpus=$4 memory=$5 limit=$6
    shift 6
        local receipt=$root/$stage-job-id job command name=w37-$stage
    if [[ -e $root/stacked ]]; then name=w37-stacked; fi
    if [[ ! -s $receipt ]]; then
        printf -v command 'exec bash %q %q' "$runner/run.sh" "$stage"
        job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s -N1 -n1 --gres="gpu:$gpus" \
            -c "$cpus" --mem="$memory" -t "$limit" --array="$range" --job-name="$name" \
            --output="$root/logs/%A_%a.log" "$@" --wrap="$command")
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    printf '%s %s\n' "$stage" "$(cat "$receipt")"
}

if [[ -e $root/stacked ]]; then
    submit fixed 0-5%3 1 8 32G 00:30:00
    exit
fi
submit base 0-1 4 24 128G 04:30:00
submit fixed 0-5%3 1 8 32G 00:30:00
submit fresh 0-5%3 1 8 32G 01:30:00 --dependency="afterok:$(cat "$root/base-job-id")" --kill-on-invalid-dep=yes
