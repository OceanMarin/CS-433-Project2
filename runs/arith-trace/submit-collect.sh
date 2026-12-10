#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$runner/jed"
read -r census_job < "$root/census-job-id"
transfer=/work/cs-433/team_test/bche/$(basename "$root")-transfer
cd "$root"
tar -xzf "$transfer/traces.tar.gz"
sha256sum --quiet -c "$transfer/trace-files.sha256"
opts=(--account=cs-433 --qos=academic --partition=academic --cpus-per-task=8 --mem=16G --time=00:35:00
      --job-name=w40-collect --dependency="afterany:${census_job%%;*}"
      --output="$root/logs/collect-%j.log" --wrap="bash '$runner/collect.sh'")
if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${opts[@]}"
else
    sbatch --parsable "${opts[@]}" | tee "$root/collect-job-id"
fi
