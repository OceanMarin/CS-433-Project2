#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
if [[ ! -s "$root/job-id" ]]; then
    options=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --mem=40G --gres=gpu:1
             -t 02:00:00 --array=0-5%2 --job-name=w37-magicoder512
             --output="$root/logs/%A_%a.log" --wrap="bash $runner/run.sh")
    sbatch --test-only "${options[@]}"
    job=$(sbatch --parsable "${options[@]}")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    printf '%s\n' "$job" > "$root/job-id"
fi
printf 'Magicoder %s, W38 control %s tasks 3–5\n' "$(cat "$root/job-id")" "$(cat "$control/w2.job-id")"
