#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/sft_setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"

common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --gres=gpu:1)

submit() {
    local slot=$1 job
    shift
    local receipt=$root/$slot-job-id
    if [[ ! -s $receipt ]]; then
        sbatch --test-only "${common[@]}" "$@" >&2
        job=$(sbatch --parsable "${common[@]}" "$@")
        [[ ${job%%;*} =~ ^[0-9]+$ ]]
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    cat "$receipt"
}

screen=$(submit sft-screen -c8 --mem=40G -t 01:40:00 --array=0-5%6 --job-name=w35-sft-screen \
    --output="$root/logs/sft-screen-%A_%a.log" --wrap="bash $runner/sft.sh screen")
printf 'sft-screen %s\n' "$screen"

gate=$(submit sft-gate -c2 --mem=8G -t 00:05:00 --job-name=w35-sft-gate \
    --dependency="afterok:$screen" --kill-on-invalid-dep=yes \
    --output="$root/logs/sft-gate-%j.log" --wrap="bash $runner/sft.sh gate")
printf 'sft-gate %s\n' "$gate"

extend=$(submit sft-extend -c8 --mem=40G -t 01:40:00 --array=0-5%6 --job-name=w35-sft-extend \
    --dependency="afterok:$gate" --kill-on-invalid-dep=yes \
    --output="$root/logs/sft-extend-%A_%a.log" --wrap="bash $runner/sft.sh extend")
printf 'sft-extend %s\n' "$extend"
