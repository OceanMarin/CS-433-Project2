#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/shared"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/source.sha256"
sha256sum -c "$combo/trainer.sha256"
cp "$combo/runner/trainer.py" "$root/shared/trainer.py"
cp "$combo/runner/report.py" "$root/shared/combo_reference.py"
cp "$combo/w5-trainer.py" "$root/shared/w5-trainer.py"
cp "$combo/w5-capture.py" "$root/shared/w5-capture.py"
sha256sum -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
sha256sum "$repo/scripts/chat_sft.py" "$root/shared/"*.py "$runner/"*.sh "$runner/report.py" > "$root/source.sha256"
"$python" "$runner/report.py" preview "$root" > "$root/budget-preview.json"
