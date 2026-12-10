#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
receipt=$root/combo-all.job-id
if [[ ! -s $receipt ]]; then
    options=(-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1 -c8 --mem=40G
        -t 02:00:00 --array=0-5%6 --job-name=w48-combo-all
        --output="$root/logs/combo-all-%A_%a.log" --wrap="bash $runner/run.sh")
    sbatch --test-only "${options[@]}"
    job=$(sbatch --parsable "${options[@]}")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$receipt"
fi
printf 'combo-all %s\n' "$(cat "$receipt")"
