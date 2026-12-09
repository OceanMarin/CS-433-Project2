#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
common=(-A cs-433 --qos=academic -p l40s -N1 -n1)

submit() {
    local label=$1
    shift
    local receipt=$root/$label.job-id job
    if [[ -f $receipt ]]; then
        job=$(cat "$receipt")
        if [[ $job =~ ^[0-9]+$ ]]; then
            printf '%s\n' "$job"
            return
        fi
    fi
    sbatch --test-only "${common[@]}" "$@" >&2 || return
    job=$(sbatch --parsable "${common[@]}" "$@") || return
    [[ ${job%%;*} =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "${job%%;*}" | tee "$receipt"
}

probe=$(submit probe --gres=gpu:1 -c8 --mem=40G -t 00:25:00 --job-name=w38-probe \
    --output="$root/logs/probe-%j.log" --wrap="bash $runner/run.sh probe")
echo "probe $probe"
fixed=$(submit fixed --gres=gpu:1 -c8 --mem=40G -t 03:00:00 --job-name=w38-fixed \
    --array=0-29%4 --dependency="afterok:$probe" --kill-on-invalid-dep=yes \
    --output="$root/logs/fixed-%A_%a.log" --wrap="bash $runner/run.sh fixed")
echo "fixed $fixed"
if [[ ${1:-} == all ]]; then
    pretrain=$(submit pretrain --gres=gpu:4 -c32 -t 14:00:00 --requeue --job-name=w38-pretrain \
        --dependency="afterok:$probe" --kill-on-invalid-dep=yes \
        --output="$root/logs/pretrain-%j.log" --wrap="bash $runner/pretrain.sh")
    echo "pretrain $pretrain"
    realloc=$(submit reallocation --gres=gpu:1 -c8 --mem=40G -t 08:00:00 --job-name=w38-realloc \
        --array=0-23%4 --dependency="afterok:$pretrain" --kill-on-invalid-dep=yes \
        --output="$root/logs/reallocation-%A_%a.log" --wrap="bash $runner/run.sh reallocation")
    echo "reallocation $realloc"
fi
