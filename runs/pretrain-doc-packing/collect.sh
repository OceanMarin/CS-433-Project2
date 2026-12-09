#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sacct -j "$(cat "$root/pair-job-id"),$(cat "$root/sft-job-id"),$(cat "$root/packing-sft-job-id")" -X -P \
    -o JobID,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocTRES > "$root/job-receipts.psv"
"$python" "$runner/report.py" "$root"
