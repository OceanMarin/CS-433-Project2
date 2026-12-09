#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
jobs="$(cat "$root/pretrain-job-id"),$(cat "$root/sft-job-id")"
if [[ -s $root/sft-retry-job-id ]]; then
    jobs+=",$(cat "$root/sft-retry-job-id")"
fi
sacct -j "$jobs" -X -n -P --format=JobID,State,ExitCode,Elapsed,NodeList > "$root/job-receipts.psv"
cmp "$root/combo_report.py" "$combo/runner/report.py"
cmp "$root/tail_trainer.py" "$combo/runner/trainer.py"
matched=${1:-/scratch/bche/cs433-base-selection-9796ab9/d12}
PYTHONPATH="$combo/runner:$PYTHONPATH" "$python" "$runner/collect.py" "$root" "$combo" "$w2" "$matched"
