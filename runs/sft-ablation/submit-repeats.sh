#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
original=$(cat "$root/job-id")
test ! -e "$root/repeat-jobs.psv"
"$python" "$runner/report.py" preflight "$root" > "$root/preflight-repeat.tmp"
mv "$root/preflight-repeat.tmp" "$root/preflight.json"

launch_lane() {
    local tasks=$1
    local dependency=$2
    local job
    local flags=()
    if [[ -n $dependency ]]; then
        flags+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
    fi
    job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
        -t 01:25:00 --time-min=00:45:00 --array="$tasks%1" --job-name=sft-seed \
        --output="$root/logs/sft-%A_%a.out" --error="$root/logs/sft-%A_%a.err" \
        "${flags[@]}" --wrap="bash $runner/run-repeat.sh")
    printf '%s|%s|%s\n' "${job%%;*}" "$tasks" "$dependency" | tee -a "$root/repeat-jobs.psv"
}

# One lane is already free after the two completed arms and the original
# seed-123 job taking one of their slots. The other lanes wait for a GPU to free.
launch_lane '5,7' ''
launch_lane '6,8' "${original}_0"
launch_lane '9,11,13' "${original}_3"
launch_lane '10,12,14' "${original}_4"
