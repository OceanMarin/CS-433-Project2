#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8
for rep in a b; do
    test ! -e "$root/$rep.job-id"
    opt=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G --time=01:30:00
         --job-name="w59-$rep" --output="$root/logs/$rep-%j.out" --error="$root/logs/$rep-%j.err"
         --wrap="bash $runner/run.sh $rep")
    sbatch --test-only "${opt[@]}"
    job=$(sbatch --parsable "${opt[@]}")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" | tee "$root/$rep.job-id"
done
