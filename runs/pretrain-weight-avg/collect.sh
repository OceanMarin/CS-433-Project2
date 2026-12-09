#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum -c "$root/source.sha256" >&2
for stage in train sft; do
    job=$(cat "$root/$stage-job-id")
    sacct -j "$job" -X -n -P --format=JobID,State,ExitCode,Elapsed,NodeList > "$root/$stage-receipts.psv"
done
temporary=$(mktemp "$root/results.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"$python" "$runner/report.py" "$root" > "$temporary"
mv -T "$temporary" "$root/results.md"
cat "$root/results.md"
