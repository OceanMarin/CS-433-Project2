#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
exec 8>"$root/submit.lock"
flock -n 8
test ! -e "$root/job-id"
"$python" "$runner/report.py" gate "$root" "$w36" > "$root/gate.tmp"
mv "$root/gate.tmp" "$root/gate.json"
sha256sum "$root/preflight.json" "$root/gate.json" > "$root/plan.sha256"
last=$("$python" "$runner/report.py" last-index "$root")
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 01:10:00 --array="0-$last%4" --job-name=w36c-parent \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
