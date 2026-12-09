#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum -c "$root/source.sha256"

submit() {
    local job receipt=$root/$1-job-id
    shift
    if [[ -f $receipt ]]; then
        job=$(<"$receipt")
        if [[ -n $job ]]; then
            [[ $job =~ ^[0-9]+$ ]] || return 1
            printf '%s\n' "$job"
            return
        fi
    fi
    sbatch --test-only "$@" >&2 || return
    job=$(sbatch --parsable "$@") || return
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$job" > "$receipt.tmp" || return
    mv -T "$receipt.tmp" "$receipt" || return
    printf '%s\n' "$job"
}

common=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G)
train=$(submit train "${common[@]}" -t 16:00:00 --job-name=w23-pre-avg \
    --output="$root/logs/base-%j.log" --wrap="bash $runner/run.sh")
sft=$(submit sft "${common[@]}" -t 01:15:00 --job-name=w23-sft-avg --array=0-5%3 \
    --dependency="afterok:$train" --kill-on-invalid-dep=yes \
    --output="$root/logs/sft-%A_%a.log" --wrap="bash $runner/sft.sh")
printf 'train=%s\nsft=%s\n' "$train" "$sft"
