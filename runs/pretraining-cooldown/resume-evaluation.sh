#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

exec 9>"$experiment/submit.lock"
flock -n 9
test ! -e "$experiment/evaluation-job-id"
training=$(cat "$experiment/train-job-id")
test -z "$(squeue -h -j "$training")"
for arm in fineweb 20-40-40; do
    test -e "$experiment/$arm/base.training-complete"
    test -e "$experiment/$arm/sft.training-complete"
    test -s "$experiment/$arm/base.ledger.json"
done

job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:4 -c 32 -t 00:20:00 --time-min=00:10:00 \
      --array=0-1 --job-name=cs433-cooldown-eval --output="$scratch/logs/slurm-%A_%a.log" \
      --wrap="COOLDOWN_EVAL_ONLY=1 bash $experiment/run.sh")
printf '%s\n' "${job%%;*}" | tee "$experiment/evaluation-job-id"
