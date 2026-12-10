#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

test -f "$root/prepared"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8

common=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G)

submit_stage() {
    local stage=$1 array=$2 limit=$3 dep=${4:-}
    local receipt=$root/$stage.job-id
    if [[ -s $receipt ]]; then
        cat "$receipt"
        return 0
    fi
    local opts=("${common[@]}" -t "$limit" --array="$array" --job-name="w54-$stage"
                --output="$root/logs/$stage-%A_%a.out" --error="$root/logs/$stage-%A_%a.err"
                --wrap="bash $runner/run.sh $stage")
    if [[ -n $dep ]]; then
        opts+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
    fi
    sbatch --test-only "${opts[@]}" >&2
    local job
    job=$(sbatch --parsable "${opts[@]}")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    printf '%s\n' "$job" > "$receipt"
    printf '%s\n' "$job"
}

j0=$(submit_stage stage0 "0-5%6" "00:25:00")
j1=$(submit_stage stage1 "0-17%6" "01:00:00" "$j0")
j2=$(submit_stage stage2 "0-2%3" "01:00:00" "$j1")
j3=$(submit_stage stage3 "0-2%3" "01:00:00" "$j2")

printf 'stage0=%s stage1=%s stage2=%s stage3=%s\n' "$j0" "$j1" "$j2" "$j3" | tee "$root/jobs.summary"
