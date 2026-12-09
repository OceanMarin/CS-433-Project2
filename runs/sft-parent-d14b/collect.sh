#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/source.sha256" >&2
sacct -j "$(cat "$root/job-id")" -X -n -P --format=JobID,State,ExitCode,Elapsed,NodeList > "$root/job-receipts.psv"
temporary=$(mktemp "$root/results.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"$python" "$runner/report.py" markdown "$root" > "$temporary"
mv "$temporary" "$root/results.md"
cat "$root/results.md"
