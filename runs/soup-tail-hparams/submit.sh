#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8

submit() {
    local stage=$1 job
    shift
    test ! -e "$root/$stage.job-id"
    local opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 --job-name="w57-$stage"
                --output="$root/logs/$stage-%A_%a.out" --error="$root/logs/$stage-%A_%a.err")
    job=$(sbatch --parsable "${opts[@]}" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$root/$stage.job-id"
    printf '%s %s\n' "$stage" "${job%%;*}"
}

gpu=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G
     --time=00:35:00 --wrap="bash $runner/run.sh")
gate_job=(-c2 --mem=6G --gres=gpu:1 --time=00:10:00 --wrap="bash $runner/submit.sh gate")

case ${1:-screen} in
    screen)
        sbatch --test-only "${gpu[@]}" --array=0-14%6
        sbatch --test-only -A cs-433 --qos=academic -p l40s "${gate_job[@]}"
        submit screen "${gpu[@]}" --array=0-14%6
        submit gate "${gate_job[@]}" --dependency="afterok:$(cat "$root/screen.job-id")" --kill-on-invalid-dep=yes
        ;;
    gate)
        slots=$("$python" "$runner/study.py" "$root" gate)
        if [[ -n $slots ]]; then
            submit extend "${gpu[@]}" --array="$slots%6"
        else
            echo "No arm cleared the W57 gate"
            printf 'none\n' > "$root/extend.skipped"
        fi
        ;;
    *) exit 2 ;;
esac
