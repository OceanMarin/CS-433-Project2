#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
for stage in sft-screen ctrl-screen rl-screen gate sft-r03 ctrl-r03 rl-r03; do
    if [[ -f $root/$stage.job-id ]]; then
        sacct -X -j "$(cat "$root/$stage.job-id")" -o JobID%24,State,ExitCode,Elapsed,NodeList
    fi
done
"$python" "$runner/study.py" "$root" collect | tee "$root/results/REPORT.md"
