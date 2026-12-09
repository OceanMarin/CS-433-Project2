#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

ids=$(paste -sd, "$root/train-job-id" "$root/sft-job-id" | paste -sd,)
sacct -X -P -j "$ids" --format=JobID,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocTRES > "$root/scheduler.psv"
"$python" "$runner/report.py" "$root" > "$root/RESULTS.md.tmp"
mv -T "$root/RESULTS.md.tmp" "$root/RESULTS.md"
cd "$root"
tar -czf compact-evidence.tar.gz RESULTS.md prep-job-id train-job-id sft-job-id scheduler.psv jed.psv \
    capacity.json preflight.json source.sha256 outputs.sha256 selection/selection.json \
    {markers,quality,random}/{base,bpb}.json {markers,quality,random}/results/B-s*-{75,100}.json \
    {markers,quality,random}/nanochat/chatsft_checkpoints/B-s*/meta_{000075,000100}.json
