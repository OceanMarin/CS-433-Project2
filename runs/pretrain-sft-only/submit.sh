#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mode=${1:?Use check or submit}
seed=${2:?Use pretraining seed 42 or 123}
shift 2
[[ $mode == check || $mode == submit ]]
case "$seed:$#" in
    42:0) names=(retain targeted) ;;
    123:1|123:2)
        names=("$@")
        for name in "${names[@]}"; do [[ $name == retain || $name == targeted ]]; done
        [[ ${names[0]} != "${names[1]:-}" ]]
        ;;
    *) echo 'Use seed 42 with no arm arguments, or seed 123 with eligible candidate names.' >&2; exit 2 ;;
esac
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 9>"$root/submit.lock"
flock -n 9

common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --no-requeue)
pre_receipt=$root/pre-s$seed-job-id
arm_receipt=$root/pre-s$seed-arms.txt
tags=()
for name in control "${names[@]}"; do tags+=("$name-s$seed"); done
if [[ -s $arm_receipt ]]; then
    [[ "$(cat "$arm_receipt")" == "${tags[*]}" ]]
fi
# Running the bases consecutively in one allocation keeps GPU identities and rank order matched.
pre=("${common[@]}" --gres=gpu:4 -c32 -t 12:00:00 --job-name="w39-pre-s$seed"
     --output="$root/logs/pre-s$seed-%j.log"
     --wrap="set -e; for arm in ${tags[*]}; do bash $runner/run.sh \$arm; done")
sft_args() {
    sft=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%2
         --job-name="w39-$arm-sft" --output="$root/logs/$arm-sft-%A_%a.log"
         --wrap="bash $runner/sft.sh $arm")
}
if [[ $mode == check ]]; then
    sbatch --test-only "${pre[@]}"
    for arm in "${tags[@]}"; do
        sft_args
        sbatch --test-only "${sft[@]}"
    done
    exit 0
fi

if [[ ! -s $pre_receipt ]]; then
    printf '%s\n' "${tags[*]}" > "$arm_receipt"
    job=$(sbatch --parsable "${pre[@]}")
    printf '%s\n' "${job%%;*}" > "$pre_receipt"
fi
job=$(cat "$pre_receipt")
for arm in "${tags[@]}"; do
    sft_args
    receipt=$root/$arm/sft-job-id
    if [[ ! -s $receipt ]]; then
        sft_job=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$job" "${sft[@]}")
        printf '%s\n' "${sft_job%%;*}" > "$receipt"
    fi
    printf '%s|%s|%s\n' "$arm" "$job" "$(cat "$receipt")"
done
