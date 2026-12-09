#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

array=$(cat "$root/job-id")
cd "$root"
mapfile -t tasks < <(cat results/*.job | sort -u)
test "${#tasks[@]}" = 15
sacct -j "$array" -X -P --format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList,AllocTRES > job-receipts.psv
for task in "${tasks[@]}"; do
    awk -F'|' -v task="$task" '$1 == task && $3 == "COMPLETED" && $4 == "0:0" { found=1 } END { exit !found }' job-receipts.psv
done
(cd "$repo" && sha256sum -c "$runner/protected.sha256")
sha256sum -c trainer.sha256
"$python" "$runner/report.py" collect "$root"
sha256sum RESULTS.md preflight.json job-receipts.psv trainer.sha256 runner/* results/* > results.sha256
sha256sum --quiet -c results.sha256
