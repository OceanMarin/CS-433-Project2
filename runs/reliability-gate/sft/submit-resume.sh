#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 8>"$runner/submit.lock"
flock -n 8

indices=(2 5 8)
name=w34-rl-recovery
if [[ $W34_PROFILE == stacked-rl ]]; then
    indices=(0 1 2 3 4 5)
    name=w34-stacked-rl-recovery
fi
array=$(IFS=,; echo "${indices[*]}")
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
sha256sum --quiet -c "$runner/rl-frozen.sha256"
if [[ ! -f $runner/source.sha256 ]]; then
    files=("$runner/"*.sh "$runner/"*.py "$runner/rl-frozen.sha256")
    if [[ -f $runner/profile ]]; then files+=("$runner/profile"); fi
    sha256sum "${files[@]}" > "$runner/source.sha256"
fi
sha256sum --quiet -c "$runner/source.sha256"
"$python" "$runner/verify_rl.py" recovery-check "$root" "${indices[@]}"
options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
    -t 01:15:00 --array="$array%3" --job-name="$name"
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/resume.sh")
if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${options[@]}"
    exit
fi
test "$#" -eq 0
test ! -e "$runner/job-id"
job=$(sbatch --parsable "${options[@]}")
printf '%s\n' "${job%%;*}" | tee "$runner/job-id"
