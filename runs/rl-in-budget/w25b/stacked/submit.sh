#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$root/prepared"
exec 8>"$root/submit.lock"
flock -n 8
seeds=(1 2 42)
for i in 0 1 2; do
    seed=${seeds[i]}
    for arm in control stacked; do
        index=$((3*i))
        if [[ $arm == stacked ]]; then
            index=$((index+2))
        fi
        dep=5238352_$index
        tag=$arm-s$seed
        args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
              -t 00:55:00
              --job-name="w25b-rl-$tag" --output="$root/logs/%j.out" --error="$root/logs/%j.err"
              --wrap="bash $runner/run.sh $arm $seed")
        if [[ ! -f "$w28b/results/$tag.tail25-ready" ]]; then
            args+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
        fi
        if [[ ${1:-} == --test-only ]]; then
            sbatch --test-only "${args[@]}"
        elif [[ ! -f $root/$tag.job ]]; then
            job=$(sbatch --parsable "${args[@]}")
            printf '%s\t%s\t%s\n' "$tag" "$dep" "${job%%;*}" | tee "$root/$tag.job"
        fi
    done
done
