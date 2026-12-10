#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/plan.sha256"
exec 8>"$root/submit.lock"
flock -n 8
test ! -e "$root/interp.job-id"
count=$("$python" "$runner/design.py" "$root" count)
options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
         --array="0-$((count - 1))%6" --time=00:15:00 --job-name=soup-interp
         --output="$root/logs/interp-%A_%a.out" --error="$root/logs/interp-%A_%a.err"
         --wrap="bash $runner/run.sh")
sbatch --test-only "${options[@]}"
job=$(sbatch --parsable "${options[@]}")
[[ ${job%%;*} =~ ^[0-9]+$ ]]
printf '%s\n' "${job%%;*}" > "$root/interp.job-id"
printf 'interp %s (array 0-%d%%6)\n' "${job%%;*}" "$((count - 1))"
