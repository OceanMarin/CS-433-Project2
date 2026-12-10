#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
for mode in train soup; do
    if [[ -f $root/$mode.job-id ]]; then
        sacct -X -j "$(cat "$root/$mode.job-id")" -o JobID%24,State,ExitCode,Elapsed,NodeList
    fi
done
"$python" "$runner/study.py" "$root" collect | tee "$root/results/REPORT.md"
