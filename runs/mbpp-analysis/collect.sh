#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
if [[ -s $root/job-id ]]; then
    sacct -X -n -P -j "$(cat "$root/job-id")" --format=JobID,JobName,State,Elapsed,ExitCode > "$root/jobs.psv"
fi
"$python" "$runner/diagnose.py" analyze "$root" > "$root/analysis.tmp"
mv "$root/analysis.tmp" "$root/analysis.md"
cat "$root/analysis.md"
