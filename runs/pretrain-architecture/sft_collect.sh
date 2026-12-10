#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/sft_setup.sh"
sha256sum --quiet -c "$root/source.sha256"
jobs=()
for slot in sft-screen sft-gate sft-extend; do
    if [[ -s $root/$slot-job-id ]]; then
        jobs+=("$(cat "$root/$slot-job-id")")
    fi
done
if (( ${#jobs[@]} > 0 )); then
    IFS=,
    sacct -j "${jobs[*]}" -X -P -o JobID,JobName,State,ExitCode,Elapsed,NodeList > "$root/jobs.psv"
fi
"$python" "$runner/sft_report.py" report "$root" "$bases_root" | tee "$root/results.md"
