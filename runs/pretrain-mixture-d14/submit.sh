#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
sha256sum -c "$root/source.sha256"
common=(-A cs-433 --qos=academic -p l40s -N1 -n1 --no-requeue)
case "${1:-}" in
    train)
        receipt=$root/train-job-id
        args=("${common[@]}" --gres=gpu:4 -c32 -t 05:00:00 --array="0-$(("${#arms[@]}" - 1))%1"
              --job-name=w31-pre --output="$root/logs/base-%A_%a.log" --wrap="bash $runner/run.sh")
        ;;
    sft)
        receipt=$root/sft-job-id
        train_job=$(cat "$root/train-job-id")
        args=("${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array="0-$(("${#arms[@]}" * 3 - 1))%3"
              --dependency="afterok:$train_job" --kill-on-invalid-dep=yes
              --job-name=w31-sft --output="$root/logs/sft-%A_%a.log" --wrap="bash $runner/sft.sh")
        ;;
    *) echo 'Use train or sft' >&2; exit 2 ;;
esac
test ! -e "$receipt"
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$receipt"
