#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G)
for group in fresh soup-early soup-late; do
    receipt=$root/$group.job-id
    if [[ ! -s $receipt ]]; then
        deps=()
        case $group in
            fresh) mode=fresh; slots=0-8%6; limit=02:00:00 ;;
            soup-early) mode=soup; slots=3-5%6; limit=00:50:00 ;;
            soup-late)
                mode=soup; slots=0-2%6; limit=00:40:00
                deps=(--dependency="aftercorr:$(cat "$root/fresh.job-id")" --kill-on-invalid-dep=yes)
                ;;
        esac
        options=("${common[@]}" "${deps[@]}" -t "$limit" --array="$slots" --job-name="w50-$group"
            --output="$root/logs/$group-%A_%a.log" --wrap="bash $runner/run.sh $mode")
        sbatch --test-only "${options[@]}"
        job=$(sbatch --parsable "${options[@]}")
        [[ ${job%%;*} =~ ^[0-9]+$ ]]
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    printf '%s %s\n' "$group" "$(cat "$receipt")"
done
