#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sacct -X -j "$(cat "$root/job-id")" -o JobID%24,State,ExitCode,Elapsed
"$python" "$runner/trunk.py" "$root" collect | tee "$root/results/REPORT.md"
