#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
cd "$repo"
export PYTHONPATH="$repo" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ -f $root/job-id ]]; then
    sacct -X -j "$(cut -d ';' -f 1 "$root/job-id")" -o JobID%20,State,ExitCode,Elapsed
fi
exec 9>"$root/collect.lock"
flock -n 9
.venv/bin/python "$root/runner/analyze.py" "$root/analysis" --weights
.venv/bin/python "$root/runner/report.py" "$root/analysis" | tee "$root/analysis/REPORT.md"
