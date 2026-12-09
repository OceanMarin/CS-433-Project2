#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
jobs=$(cat "$root/"{base,parent,tail}-job-id | paste -sd,)
sacct -j "$jobs" -X -o JobID,JobName,State,ExitCode,Elapsed,Start,End,NodeList >&2
"$python" "$runner/report.py" report "$root"
