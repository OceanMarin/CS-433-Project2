#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
cd "$runner"
exec 9>submit.lock
flock -n 9
test -s sft-lr-preflight.json
test ! -e train-job-id
test ! -e "$scratch/lr-001"
test ! -e "$scratch/lr-004"
[[ -z $(squeue -u "$USER" -n cs433-matrix-lr -h) ]]
[[ -z $(sacct -u "$USER" -X -S 2026-12-01 -n -P --name cs433-matrix-lr -o JobID) ]]
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:4 -c 32 -t 01:45:00
      --array=0-1 --job-name=cs433-matrix-lr -o "$scratch/logs/slurm-%A_%a.log"
      --wrap="bash $runner/run.sh")
sbatch --test-only "${args[@]}"
sbatch --parsable "${args[@]}" | tee train-job-id
