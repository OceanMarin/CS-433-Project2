#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/collect.lock"
flock -n 8
shopt -s nullglob
receipts=("$root/"*.job-id)
if (( ${#receipts[@]} )); then
    ids=$(paste -sd, <(cat "${receipts[@]}"))
    sacct -X -j "$ids" -n -P --format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList > "$root/jobs.psv"
fi
"$python" "$runner/report.py" collect "$root" "$archive" > "$root/results.tmp"
mv -T "$root/results.tmp" "$root/results.md"
cat "$root/results.md"
