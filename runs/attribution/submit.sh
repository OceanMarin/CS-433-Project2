#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
recipe=${1:?original, sl256 or stacked required}
test -s "$root/preflight.json"
case "$recipe" in
    original) limit=00:45:00 ;;
    sl256|stacked)
        "$python" "$runner/report.py" gate "$w28b" "$recipe"
        limit=01:20:00 ;;
    *) exit 2 ;;
esac
exec 8>"$root/$recipe.submit.lock"
flock -n 8
test ! -e "$root/$recipe.job-id"
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
      --time="$limit" --array=0-5%3 --job-name="w32-$recipe"
      --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err"
      --wrap="bash $runner/run.sh $recipe")
if [[ ${2:-} == --test-only ]]; then
    sbatch --test-only "${args[@]}"
    exit
fi
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/$recipe.job-id"
