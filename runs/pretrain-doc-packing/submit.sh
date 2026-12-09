#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
case "${1:-}" in
    pair)
        receipt=$root/pair-job-id
        args=(--gres=gpu:4 -c32 -t 13:00:00 --job-name=w29-doc-pair
              --output="$root/logs/pair-%j.log" --wrap="bash $runner/run.sh")
        ;;
    sft|packing-sft)
        if [[ $1 == packing-sft ]]; then
            array=6-8%3
            name=w29b-pack-sft
        else
            array=0-5%3
            name=w29-doc-sft
        fi
        receipt=$root/$1-job-id
        args=(--gres=gpu:1 -c8 --mem=40G -t 02:00:00 --job-name="$name" --array="$array"
              --dependency="afterok:$(cat "$root/pair-job-id")" --kill-on-invalid-dep=yes
              --output="$root/logs/sft-%A_%a.log" --wrap="bash $runner/sft.sh")
        ;;
    *) echo 'Use pair, sft or packing-sft' >&2; exit 2 ;;
esac
test ! -e "$receipt"
sbatch --test-only "${common[@]}" "${args[@]}"
job=$(sbatch --parsable "${common[@]}" "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$receipt"
