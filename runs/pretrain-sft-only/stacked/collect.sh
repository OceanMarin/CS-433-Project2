#!/usr/bin/env bash
set -euo pipefail
stacked=$(cd "$(dirname "$0")" && pwd)
source "$stacked/../runner/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$stacked/source.sha256"
jobs=()
for seed in "${base_seeds[@]}"; do
    for arm in "${arms[@]}"; do
        receipt=$stacked/$arm-s$seed/sft-job-id
        if [[ -s $receipt ]]; then jobs+=("$(cat "$receipt")"); fi
    done
done
if (( ${#jobs[@]} )); then
    job_ids=$(IFS=,; echo "${jobs[*]}")
    sacct -j "$job_ids" -X -n -P --format=JobID,JobName,State,ExitCode,Elapsed,Start,End,NodeList,Reason \
        > "$stacked/job-receipts.psv"
fi
temporary=$(mktemp "$root/readouts.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
{
    printf '# W39 original SFT readout\n\n'
    bash "$runner/collect.sh"
    printf '\n# W39 stacked SFT readout\n\n'
    "$python" "$stacked/readout.py" report "$root"
} > "$temporary"
mv "$temporary" "$root/readouts.md"
cat "$root/readouts.md"
