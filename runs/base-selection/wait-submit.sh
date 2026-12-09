#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"
exec 9>"$root/wait-submit.lock"
flock -n 9
next_scheduler_check=0
while true; do
    for depth in d12 d14; do
        if [[ ! -s $root/$depth/job-id && -e $pretrain/$depth/base.done ]]; then
            printf 'Verified base marker for %s at %s\n' "$depth" "$(date -Is)"
            bash "$runner/submit.sh" "$depth"
        fi
    done
    if [[ -s $root/d12/job-id && -s $root/d14/job-id ]]; then
        break
    fi
    if ((SECONDS >= next_scheduler_check)); then
        first_job=$(cat "$pretrain/train-job-id")
        states=$(sacct -j "$first_job" -X -P -n --format=JobID,State,Elapsed)
        printf '%s\n%s\n' "$(date -Is)" "$states"
        for index in 0 1; do
            depth=d$((12 + 2 * index))
            if [[ ! -e $pretrain/$depth/base.done ]] &&
                awk -F'|' -v id="${first_job}_$index" '$1 == id && $2 ~ /^(FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|COMPLETED)/ { found=1 } END { exit !found }' <<< "$states"; then
                printf 'Pretraining task %s ended without a verified %s base marker\n' "${first_job}_$index" "$depth" >&2
                exit 1
            fi
        done
        next_scheduler_check=$((SECONDS + 1200))
    fi
    sleep 45
done
