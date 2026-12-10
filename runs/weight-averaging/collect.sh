#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
for arm in saved strict cross; do
    job_file=$root/$arm.job-id
    if [[ -f $job_file ]]; then
        sacct -X -j "$(cat "$job_file")" -o JobID,State,ExitCode,Elapsed,NodeList
    fi
done
"$python" "$runner/report.py" "$root" | tee "$root/results/REPORT.md"
