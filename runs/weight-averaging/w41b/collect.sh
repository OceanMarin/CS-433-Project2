#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
for mode in curve train budget; do
    if [[ -f $root/$mode.job-id ]]; then
        sacct -X -j "$(cat "$root/$mode.job-id")" -o JobID%24,State,ExitCode,Elapsed
    fi
done
"$python" "$runner/readout.py" "$root" | tee "$root/results/REPORT.md"
