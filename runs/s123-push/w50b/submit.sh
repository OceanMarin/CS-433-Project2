#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G)
for group in s123-early w2 s123-late; do
    receipt=$root/$group.job-id
    if [[ ! -s $receipt ]]; then
        deps=()
        case $group in
            s123-early) base=s123; slots=3-5%6; limit=00:30:00 ;;
            w2) base=w2; slots=0-5%6; limit=00:50:00 ;;
            s123-late)
                base=s123; slots=0-2%6; limit=00:30:00
                if [[ ! -f $w50/runs/soups-s123-s3/done || ! -f $w50/runs/soups-s123-s4/done || ! -f $w50/runs/soups-s123-s5/done ]]; then
                    deps=(--dependency="aftercorr:$(cat "$w50/soup-late.job-id")" --kill-on-invalid-dep=yes)
                fi
                ;;
        esac
        options=("${common[@]}" "${deps[@]}" -t "$limit" --array="$slots" --job-name="w50b-$group"
            --output="$root/logs/$group-%A_%a.log" --wrap="bash $runner/run.sh $base")
        sbatch --test-only "${options[@]}"
        job=$(sbatch --parsable "${options[@]}")
        [[ ${job%%;*} =~ ^[0-9]+$ ]]
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    printf '%s %s\n' "$group" "$(cat "$receipt")"
done
