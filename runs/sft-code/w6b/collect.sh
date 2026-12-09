#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
ids=$(paste -sd, <(cat "$root/prep-job-id" "$root/control-job-id" "$root/broad-job-id"))
sacct -X -j "$ids" --format=JobID,JobName,State,ExitCode,Elapsed,AllocTRES,NodeList -P > "$root/job-receipts.psv"
sha256sum -c "$root/runner.sha256"
(cd "$previous" && sha256sum -c results.sha256 --quiet)
"$python" "$runner/followup_report.py" "$root" "$previous" "$base" > "$root/RESULTS.md.tmp"
cat "$previous/RESULTS.md" "$root/RESULTS.md.tmp" > "$root/RESULTS.md"
(
    cd "$root"
    sha256sum RESULTS.md dose.json job-receipts.psv runner/followup_report.py runner/collect.sh \
        results/*.json results/*.jsonl > results.sha256
)
