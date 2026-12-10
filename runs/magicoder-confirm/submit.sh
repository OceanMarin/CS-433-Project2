#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G)
for mode in fresh reuse; do
    receipt=$root/$mode.job-id
    if [[ ! -s $receipt ]]; then
        case $mode in
            fresh) limit=02:00:00; array=0-8%3 ;;
            reuse) limit=00:25:00; array=0-8%3 ;;
        esac
        options=( "${common[@]}" -t "$limit" --array="$array" --job-name="w44-$mode"
            --output="$root/logs/$mode-%A_%a.log" --wrap="bash $runner/run.sh $mode" )
        sbatch --test-only "${options[@]}"
        job=$(sbatch --parsable "${options[@]}")
        [[ ${job%%;*} =~ ^[0-9]+$ ]]
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    printf '%s %s\n' "$mode" "$(cat "$receipt")"
done
