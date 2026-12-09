#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

job=$(cat "$root/job-id")
sacct -j "$job" -X -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > "$root/job-receipts.psv"
for index in {0..11}; do
    awk -F'|' -v task="${job}_$index" \
        '$1==task && $2=="COMPLETED" && $3=="0:0" && index($6,"gres/gpu:nvidia_l40s=1") {found=1} END {exit !found}' \
        "$root/job-receipts.psv"
done
head -n 5 "$root/source.sha256" | sha256sum -c --quiet
"$python" "$runner/report.py" collect "$root" > "$root/verified-results.json"
"$python" "$runner/render_results.py" "$root/verified-results.json" "$job" > "$root/RESULTS.md"
cd "$root"
sha256sum job-receipts.psv preflight.json verified-results.json source.sha256 RESULTS.md \
    runner/{collect.sh,report.py,render_results.py} results/* > results.sha256
sha256sum -c --quiet results.sha256
