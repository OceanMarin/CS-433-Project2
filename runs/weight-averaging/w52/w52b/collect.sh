#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
for stage in main extension; do
    if [[ -f $root/$stage.job-id ]]; then
        sacct -X -j "$(cat "$root/$stage.job-id")" -o JobID%24,State,ExitCode,Elapsed,NodeList
    fi
done
"$python" "$runner/experiment.py" "$root" collect | tee "$root/results/REPORT.md"
