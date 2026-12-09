#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mode=${1:?Use check or submit}
[[ $mode == check || $mode == submit ]]
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 9>"$root/submit.lock"
flock -n 9

common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
for arm in "${arms[@]}"; do
    pre=("${common[@]}" --gres=gpu:4 -c32 -t 04:30:00 --job-name="w34-w21-pre-$arm"
         --output="$root/logs/pre-$arm-%j.log" --wrap="bash $runner/run.sh $arm")
    sft=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%2 --job-name="w34-w21-sft-$arm"
         --output="$root/logs/sft-$arm-%A_%a.log" --wrap="bash $runner/sft.sh $arm")
    if [[ $mode == check ]]; then
        sbatch --test-only "${pre[@]}"
        sbatch --test-only "${sft[@]}"
        continue
    fi
    if [[ ! -s $root/$arm/pre-job-id ]]; then
        job=$(sbatch --parsable "${pre[@]}")
        printf '%s\n' "${job%%;*}" > "$root/$arm/pre-job-id"
    fi
    job=$(cat "$root/$arm/pre-job-id")
    if [[ ! -s $root/$arm/sft-job-id ]]; then
        sft_job=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$job" "${sft[@]}")
        printf '%s\n' "${sft_job%%;*}" > "$root/$arm/sft-job-id"
    fi
    printf '%s|%s|%s\n' "$arm" "$job" "$(cat "$root/$arm/sft-job-id")"
done
