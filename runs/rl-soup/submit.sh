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
    local opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 --job-name="w53-$stage"
                --output="$root/logs/$stage-%A_%a.out" --error="$root/logs/$stage-%A_%a.err")
    job=$(sbatch --parsable "${opts[@]}" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$root/$stage.job-id"
    printf '%s %s\n' "$stage" "${job%%;*}"
}

sft_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=00:45:00)
ctrl_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=00:15:00)
rl_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=03:30:00)
gate_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c2 --mem=6G --time=00:10:00
           --wrap="bash $runner/submit.sh gate")

case ${1:-screen} in
    screen)
        sbatch --test-only "${sft_opts[@]}" --array=0-3%6 --wrap="bash $runner/run.sh sft"
        sbatch --test-only "${ctrl_opts[@]}" --array=0-1%6 --wrap="bash $runner/run.sh ctrl"
        sbatch --test-only "${rl_opts[@]}" --array=0-7%6 --wrap="bash $runner/run.sh rl"
        sbatch --test-only "${gate_opts[@]}"
        submit sft-screen "${sft_opts[@]}" --array=0-3%6 --wrap="bash $runner/run.sh sft"
        submit ctrl-screen "${ctrl_opts[@]}" --array=0-1%6 --wrap="bash $runner/run.sh ctrl" \
            --dependency="afterok:$(cat "$root/sft-screen.job-id")"
        submit rl-screen "${rl_opts[@]}" --array=0-7%6 --wrap="bash $runner/run.sh rl" \
            --dependency="afterok:$(cat "$root/ctrl-screen.job-id")"
        submit gate "${gate_opts[@]}" --dependency="afterok:$(cat "$root/rl-screen.job-id")"
        ;;
    gate)
        slots=$("$python" "$runner/study.py" "$root" gate)
        if [[ -n $slots ]]; then
            array_spec=$slots
            if [[ $slots == *,* ]]; then array_spec="$slots%6"; fi
            submit sft-r03 "${sft_opts[@]}" --array=4-5%6 --wrap="bash $runner/run.sh sft"
            submit ctrl-r03 "${ctrl_opts[@]}" --wrap="bash $runner/run.sh ctrl 2" \
                --dependency="afterok:$(cat "$root/sft-r03.job-id")"
            submit rl-r03 "${rl_opts[@]}" --array="$array_spec" --wrap="bash $runner/run.sh rl" \
                --dependency="afterok:$(cat "$root/ctrl-r03.job-id")"
        else
            echo "No RL arm cleared the W53 gate (mean >= 47.0% or delta vs control >= +1.0 pp)"
        fi
        ;;
    *) exit 2 ;;
esac
