#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
ranking=$root/ranking
standard=$(cat "$ranking/standard-job-id")
special=$(cat "$ranking/lr001-job-id")
initial=$(cat "$root/train-job-id")
sacct -j "$initial,$standard,$special" -X -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES \
    > "$ranking/job-receipts.psv"
for job in "${initial}_0" "${initial}_1" "${special}_0" "${standard}_1" "${standard}_2"; do
    awk -F'|' -v job="$job" '$1==job && $2=="COMPLETED" && $3=="0:0" && index($6,"gres/gpu:nvidia_l40s=1") {ok=1} END {exit !ok}' \
        "$ranking/job-receipts.psv"
done
for arm in fw60fm40-lr001 fw60fm40-lr002 fineweb; do
    "$venv/bin/python" "$root/rank_verify.py" result "$ranking" "$arm"
done
"$venv/bin/python" "$root/optimizer_check.py" "$root"
"$venv/bin/python" "$root/ranking_report.py" "$root"
cd "$ranking"
sha256sum -- RANKING.md ranking.json optimizer-evidence.json preflight.json job-receipts.psv \
    {fw60fm40-lr001,fw60fm40-lr002,fineweb}.{verified.json,analysis.txt,slurm} \
    nanochat/results/{fw60fm40-lr001,fw60fm40-lr002,fineweb}{.json,_outputs.jsonl} > results.sha256
sha256sum -c results.sha256
