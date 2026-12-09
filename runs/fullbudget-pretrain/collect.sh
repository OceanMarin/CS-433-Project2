#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
cd "$root"
prep=$(cat prep-job-id)
train=$(cat train-job-id)
sacct -X -j "$prep,$train" -P -o JobID,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocTRES \
    > job-receipts.psv
jed_receipts=()
if [[ -s jed-job-receipt.psv ]]; then
    jed_receipts=(jed-job-receipt.psv jed-inputs.sha256 jed-outputs.sha256)
fi
tar -czf evidence.tar.gz budget-preflight.json inputs.json manifests job-receipts.psv "${jed_receipts[@]}" \
    d{12,14}/{verified,evaluation}.json d{12,14}/{predictions.jsonl,analysis.txt}
