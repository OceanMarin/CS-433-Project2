#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
ids=$(paste -sd, "$root/train-job-id" "$root/sft-job-id" | paste -sd,)
sacct -X -P -j "$ids" --format=JobID,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocTRES > "$root/scheduler.psv"
"$python" "$runner/report.py" "$root" > "$root/RESULTS.md.tmp"
mv -T "$root/RESULTS.md.tmp" "$root/RESULTS.md"
cd "$root"
tar -czf compact-evidence.tar.gz RESULTS.md audit preflight.json source.sha256 scheduler.psv train-job-id sft-job-id \
    {rule-s42,rule-s123}/{base,bpb}.json rule-s123/initialization \
    {rule-s42,rule-s123}/results/t-s*-{50,75,100}.json \
    {rule-s42,rule-s123}/nanochat/chatsft_checkpoints/t-s*/meta_{000050,000075,000100}.json
