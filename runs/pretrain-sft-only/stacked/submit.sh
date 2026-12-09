#!/usr/bin/env bash
set -euo pipefail
stacked=$(cd "$(dirname "$0")" && pwd)
source "$stacked/../runner/setup.sh"
mode=${1:?Use check or submit}
seed=${2:?Expected the pretraining seed of an existing allocation}
[[ $mode == check || $mode == submit ]]
[[ $seed == 42 || $seed == 123 ]]
pre=$(cat "$root/pre-s$seed-job-id")
read -r -a tags < "$root/pre-s$seed-arms.txt"
(( ${#tags[@]} >= 2 ))
source "$stacked/recipe.sh"
test "$((parent_seq * parent_batch))" -eq 98304
test "$((parent_seq * parent_micro))" -eq 6144
sha256sum --quiet -c "$root/source.sha256"
exec 9>"$stacked/submit.lock"
flock -n 9
if [[ ! -s $stacked/source.sha256 ]]; then
    for script in "$stacked/"*.sh; do bash -n "$script"; done
    "$python" "$stacked/readout.py" preflight "$root" \
        "$parent_mix" "$parent_updates" "$parent_seq" "$parent_micro" "$parent_batch"
    sha256sum "$stacked/"*.sh "$stacked/readout.py" > "$stacked/source.sha256"
fi
sha256sum --quiet -c "$stacked/source.sha256"

for tag in "${tags[@]}"; do
    mkdir -p "$stacked/$tag"
    receipt=$stacked/$tag/sft-job-id
    args=(-A cs-433 --qos=academic -p l40s -N1 -n1 --no-requeue
          --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%2
          --dependency="afterok:$pre" --kill-on-invalid-dep=yes
          --job-name="w39-$tag-stacked" --output="$root/logs/$tag-stacked-%A_%a.log"
          --wrap="bash $stacked/run.sh $tag")
    if [[ $mode == check ]]; then
        sbatch --test-only "${args[@]}"
        continue
    fi
    if [[ ! -s $receipt ]]; then
        job=$(sbatch --parsable "${args[@]}")
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    printf '%s|%s|%s\n' "$tag" "$pre" "$(cat "$receipt")"
done
