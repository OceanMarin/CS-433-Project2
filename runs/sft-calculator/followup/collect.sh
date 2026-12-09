#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
phase=${1:?screen or full}
verify_jobs() {
    local name=$1 count=$2 job index
    job=$(cat "$root/$name-job-id")
    sacct -j "$job" -X -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > "$root/$name-receipts.psv"
    for ((index=0; index<count; index++)); do
        awk -F'|' -v task="${job}_$index" \
          '$1==task && $2=="COMPLETED" && $3=="0:0" && index($6,"gres/gpu:nvidia_l40s=1") {found=1} END {exit !found}' \
          "$root/$name-receipts.psv"
    done
}
verify_jobs screen 9
sha256sum -c --quiet "$root/source.sha256"
if [[ $phase == screen ]]; then
    "$python" "$runner/report.py" "$root" "$original" screen > "$root/screen-results.json"
    "$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sweep_arm"])' "$root/screen-results.json" > "$root/sweep-arm"
elif [[ $phase == full ]]; then
    verify_jobs sweep 3
    "$python" "$runner/report.py" "$root" "$original" full > "$root/verified-results.json"
    "$python" "$runner/render.py" "$root" > "$root/APPENDIX.md"
    cd "$root"
    sha256sum {screen,sweep}-receipts.psv {screen,sweep}-job-id sweep-arm {screen,verified}-results.json \
        preflight.json APPENDIX.md source.sha256 runner/{report,render}.py results/* > results.sha256
    sha256sum -c --quiet results.sha256
else
    exit 2
fi
