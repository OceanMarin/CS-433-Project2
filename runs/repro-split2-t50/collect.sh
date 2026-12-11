#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
for rep in a b; do
    if [[ -f $root/$rep.job-id ]]; then
        sacct -X -j "$(cat "$root/$rep.job-id")" -o JobID,State,ExitCode,Elapsed,NodeList
    fi
done
"$python" "$runner/report.py" "$root" collect | tee "$root/REPORT.md"
