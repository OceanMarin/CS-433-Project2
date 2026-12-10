#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G)
for mode in fresh reuse; do
    receipt=$root/$mode.job-id
    if [[ -s $receipt ]]; then
        printf '%s %s\n' "$mode" "$(cat "$receipt")"
        continue
    fi
    case $mode in
        fresh) limit=02:00:00; array=0-5%3 ;;
        reuse) limit=00:20:00; array=0-5%2 ;;
    esac
    options=( "${common[@]}" -t "$limit" --array="$array" --job-name="w42-$mode"
        --output="$root/logs/$mode-%A_%a.log" --wrap="bash $runner/run.sh $mode" )
    sbatch --test-only "${options[@]}"
    job=$(sbatch --parsable "${options[@]}")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$receipt"
    printf '%s %s\n' "$mode" "${job%%;*}"
done
