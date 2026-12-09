#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs"
exec 9>"$root/submit.lock"
flock -n 9
"$python" "$runner/verify.py" budget "$root"

case "${1:-}" in
    prepare)
        test ! -e "$root/prep-job-id"
        partition=${2:?Pass an authorized data preparation partition}
        shift 2
        args=(-A cs-433 --qos=academic -p "$partition" -N1 -n1 -c "${PREP_CPUS:-5}" --mem="${PREP_MEM:-28G}" -t 01:30:00
              --job-name=fullbudget-data --output="$root/logs/prep-%j.log"
              --wrap="bash $runner/prepare.sh" "$@")
        receipt=$root/prep-job-id
        ;;
    train)
        test ! -e "$root/train-job-id"
        test -s "$root/inputs.json"
        args=(-A cs-433 --qos=academic -p l40s --gres=gpu:4 -N1 -n1 -c32 -t 05:00:00
              --array=0-1 --job-name=fullbudget-pretrain --output="$root/logs/slurm-%A_%a.log"
              --wrap="bash $runner/run.sh")
        receipt=$root/train-job-id
        ;;
    *) echo 'Use prepare PARTITION [Slurm options] or train' >&2; exit 2 ;;
esac
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$receipt"
