#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 9>"$root/submit.lock"
flock -n 9
submit() {
    local mode=$1 slots=$2 limit=$3 job
    shift 3
    test ! -e "$root/$mode.job-id"
    local options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
                   --array="$slots%6" --time="$limit" --job-name="w51-$mode"
                   --output="$root/logs/$mode-%A_%a.out" --error="$root/logs/$mode-%A_%a.err"
                   --wrap="bash $runner/run.sh $mode")
    if [[ $# == 0 ]]; then sbatch --test-only "${options[@]}"; fi
    job=$(sbatch --parsable "${options[@]}" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$root/$mode.job-id"
    printf '%s %s\n' "$mode" "${job%%;*}"
}
if [[ $# == 0 ]]; then
    submit train 0-23 00:55:00
    submit soup 0-11 00:25:00 --dependency="afterok:$(cat "$root/train.job-id")"
else
    mode=$1
    [[ $mode == train || $mode == soup ]]
    limit=00:25:00
    if [[ $mode == train ]]; then limit=00:55:00; fi
    submit "$mode" "${2:?Pass retry slots}" "$limit"
fi
