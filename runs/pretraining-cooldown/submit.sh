#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

exec 9>"$experiment/submit.lock"
flock -n 9
test ! -e "$experiment/train-job-id"
mkdir -p "$scratch/logs" "$index"
for item in runner logs; do
    if [[ ! -L $index/$item ]]; then
        ln -sT "$scratch/$item" "$index/$item"
    fi
    [[ $(readlink "$index/$item") == "$scratch/$item" ]]
done
bash "$experiment/preflight.sh"
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:4 -c 32 -t 01:45:00
      --array=0-1 --job-name=cs433-cooldown --output="$scratch/logs/slurm-%A_%a.log"
      --wrap="bash $experiment/run.sh")
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$experiment/train-job-id"
