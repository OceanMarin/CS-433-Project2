#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

ids=$(cat "$root"/{train-job-id,sft-job-id}-{A-s42,B-s42} | paste -sd,)
sacct -X -P -j "$ids" --format=JobID,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocTRES > "$root/scheduler.psv"
sha256sum -c "$root/source.sha256"
"$python" "$runner/report.py" "$root" --arms A-s42 B-s42 > "$root/RESULTS.md.tmp"
mv -T "$root/RESULTS.md.tmp" "$root/RESULTS.md"
cd "$root"
diagnostics=()
for file in mbpp-errors.json mbpp-errors-job-id jed-errors.psv; do
    if [[ -s $file ]]; then
        diagnostics+=("$file")
    fi
done
tar -czf compact-evidence.tar.gz RESULTS.md scheduler.psv preflight.json source.sha256 outputs.sha256 \
    selection/{selection,capacity,samples}.json {train-job-id,sft-job-id}-{A-s42,B-s42} \
    {A-s42,B-s42}/{base,bpb}.json "${diagnostics[@]}"
