#!/usr/bin/env bash
set -euo pipefail
saved=$(cd "$(dirname "$0")" && pwd)
source "$saved/../recovery/setup.sh"
test "$W34_PROFILE" = stacked-rl
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$runner/source.sha256"
sha256sum --quiet -c "$saved/source.sha256"
read -r arm seed _ < <("$python" "$runner/report.py" parameters "$root" "$SLURM_ARRAY_TASK_ID")
mkdir -p "$saved/results"
exec 9>"$saved/results/$arm-s$seed.lock"
flock -n 9
test ! -e "$saved/results/$arm-s$seed.done"
"$python" "$saved/report-saved.py" "$root" start "$arm" "$seed"
for stage in parent tail25; do
    if [[ $stage == parent ]]; then
        model="sft:$arm-parent-s$seed:1416"
    else
        model="sft:$arm-s$seed:25"
    fi
    stem=$saved/results/$arm-s$seed-$stage
    "$python" -m scripts.evaluate --model "$model" --output "$stem.json" \
        --save-outputs "$stem.predictions.jsonl"
done
touch "$saved/results/$arm-s$seed.done"
