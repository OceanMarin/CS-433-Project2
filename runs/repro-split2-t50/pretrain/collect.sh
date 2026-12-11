#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
repo=/scratch/bche/cs433-marin-integration-9796ab9/repo
if [[ -f $root/job-id ]]; then
    sacct -X -j "$(cat "$root/job-id")" -o JobID,State,ExitCode,Elapsed,NodeList
fi
cd "$repo"
export PYTHONPATH=$repo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$repo/.venv/bin/python" "$runner/report.py" "$root" | tee "$root/REPORT.md"
