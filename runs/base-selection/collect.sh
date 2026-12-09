#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
for depth in d12 d14; do
    out="$root/$depth"
    job=$(cat "$out/job-id")
    sacct -j "$job" -X -n -P --format=JobID,State,ExitCode,Elapsed,NodeList > "$out/job-receipts.psv"
    "$python" "$runner/report.py" collect "$root" "$depth" > "$out/results/verified.tmp"
    mv "$out/results/verified.tmp" "$out/results/verified.json"
done
