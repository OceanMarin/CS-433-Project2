#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared"
exec 9>"$root/submit.lock"
flock -n 9

case "${1:-}" in
    train)
        test ! -e "$root/train-job-id"
        sha256sum -c "$combo/trainer.sha256"
        sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
        cp "$combo/runner/trainer.py" "$root/shared/trainer.py"
        cp "$combo/runner/report.py" "$root/shared/combo_reference.py"
        cp "$combo/w5-trainer.py" "$combo/w5-capture.py" "$root/shared/"
        sha256sum "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" "$repo/nanochat/gpt.py" \
            "$root/shared/"*.py "$runner/"*.py "$runner/"*.sh > "$root/source.sha256"
        NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" plan "$root" > "$root/preflight.json"
        args=(-A cs-433 --qos=academic -p l40s --gres=gpu:4 -N1 -n1 -c32 -t 05:00:00
              --array=0-1 --job-name=mixture-full --output="$root/logs/base-%A_%a.log"
              --wrap="bash $runner/run.sh")
        receipt=$root/train-job-id
        ;;
    sft)
        test ! -e "$root/sft-job-id"
        train_job=$(cat "$root/train-job-id")
        args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G -t 02:00:00
              --dependency="afterok:$train_job" --array=0-5%3 --job-name=mixture-combo
              --output="$root/logs/combo-%A_%a.log" --wrap="bash $runner/sft.sh")
        receipt=$root/sft-job-id
        ;;
    *) echo 'Use train or sft' >&2; exit 2 ;;
esac
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$receipt"
