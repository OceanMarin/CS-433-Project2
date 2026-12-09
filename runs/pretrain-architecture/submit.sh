#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
base=(--gres=gpu:4 -c32)

submit() {
    local slot=$1 job
    shift
    local receipt=$root/$slot-job-id
    if [[ ! -s $receipt ]]; then
        sbatch --test-only "${common[@]}" "$@" >&2
        job=$(sbatch --parsable "${common[@]}" "$@")
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    cat "$receipt"
}

pilot=$(submit pilot "${base[@]}" --array=0-3%2 -t 01:15:00 --job-name=w35-pilot \
    --output="$root/logs/pilot-%A_%a.log" --wrap="bash $runner/run.sh pilot")
printf 'pilot %s\n' "$pilot"
if [[ ${1:-} == pilot ]]; then
    exit 0
fi
for arm in w2 winner; do
    full=$(submit "full-$arm" "${base[@]}" -t 04:30:00 --job-name="w35-full-$arm" \
        --dependency="afterok:$pilot" --kill-on-invalid-dep=yes \
        --output="$root/logs/full-$arm-%j.log" --wrap="bash $runner/run.sh full $arm")
    printf 'full %s %s\n' "$arm" "$full"
    sft=$(submit "sft-$arm" --gres=gpu:1 -c8 --mem=40G -t 01:15:00 --array=0-2%3 \
        --job-name="w35-sft-$arm" --dependency="afterok:$full" --kill-on-invalid-dep=yes \
        --output="$root/logs/sft-$arm-%A_%a.log" --wrap="bash $runner/sft.sh $arm")
    printf 'sft %s %s\n' "$arm" "$sft"
done
