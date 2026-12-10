#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
gpu=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --gres=gpu:1 --mem=40G
     --time=01:45:00 --wrap="bash $runner/run.sh")

submit() {
    local wave=$1 slots=$2 job
    shift 2
    test ! -e "$root/$wave.job-id"
    job=$(sbatch --parsable "${gpu[@]}" --array="$slots%6" --job-name="w52b-$wave" \
        --output="$root/logs/$wave-%A_%a.out" --error="$root/logs/$wave-%A_%a.err" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$root/$wave.job-id"
    printf '%s %s\n' "$wave" "${job%%;*}"
}

if [[ ! -e $root/main.job-id ]]; then
    sbatch --test-only "${gpu[@]}" --array=0-8%6
    submit main 0-8
fi

dep=$(cat "$root/main.job-id")
# The completion receipt is written before the gate exits. If it already exists,
# the extension runner checks the registered third-replicate job directly.
if [[ ! -s $w52/third.job-id ]]; then
    dep+=":$(cat "$w52/gate.job-id")"
fi
submit extension 9-11 --dependency="afterok:$dep"
