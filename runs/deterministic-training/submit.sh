#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8

submit() {
    local stage=$1 gpus=$2 cpus=$3 memory=$4 limit=$5
    shift 5
    local receipt=$root/$stage-job-id job command
    local extra=()
    if [[ $stage == tail ]]; then
        extra=(--array=0-2%2 --kill-on-invalid-dep=yes --output="$root/logs/%A_%a.log")
    else
        extra=(--output="$root/logs/%j.log")
    fi
    if [[ ! -s $receipt ]]; then
        # Slurm spools its batch script. Execute run.sh from the deployed runner path.
        printf -v command 'exec bash %q %q' "$runner/run.sh" "$stage"
        job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s -N1 -n1 --gres="gpu:$gpus" \
            -c "$cpus" --mem="$memory" -t "$limit" --job-name="w27-$stage" "${extra[@]}" "$@" --wrap="$command")
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    printf '%s %s\n' "$stage" "$(cat "$receipt")"
}

submit base 4 24 128G 01:00:00
submit parent 1 8 32G 02:30:00
submit tail 1 8 32G 01:20:00 --dependency="afterok:$(cat "$root/parent-job-id")"
