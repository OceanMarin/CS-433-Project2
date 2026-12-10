#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
submit() {
    local mode=$1 count=$2 minutes=$3 job
    shift 3
    test ! -e "$root/$mode.job-id"
    local options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
                   --array="0-$((count - 1))%6" --time="$minutes" --job-name="w41b-$mode"
                   --output="$root/logs/$mode-%A_%a.out" --error="$root/logs/$mode-%A_%a.err"
                   --wrap="bash $runner/run.sh $mode")
    if [[ $mode != budget ]]; then sbatch --test-only "${options[@]}" "$@"; fi
    job=$(sbatch --parsable "${options[@]}" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$root/$mode.job-id"
    printf '%s %s\n' "$mode" "${job%%;*}"
}
case ${1:?Pass curve or budget} in
    curve)
        sha256sum --quiet -c "$root/curve.sha256"
        submit curve 75 00:25:00
        ;;
    budget)
        sha256sum --quiet -c "$root/budget.sha256"
        submit train 33 01:20:00
        submit budget 12 00:25:00 --dependency="afterok:$(cat "$root/train.job-id")"
        ;;
    *) exit 2 ;;
esac
