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
    local opts=(-A cs-433 --qos=academic -p l40s -N1 -n1 --nice=100 --job-name="w65-$stage"
                --output="$root/logs/$stage-%A_%a.out" --error="$root/logs/$stage-%A_%a.err")
    job=$(sbatch --parsable "${opts[@]}" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$root/$stage.job-id"
    printf '%s %s\n' "$stage" "${job%%;*}"
}

sft_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=01:00:00 --nice=100)
ctrl_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=00:15:00 --nice=100)
rl_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=04:30:00 --nice=100)

case ${1:-submit} in
    submit)
        sbatch --test-only "${sft_opts[@]}" --array=0-5%3 --wrap="bash $runner/run.sh sft"
        sbatch --test-only "${ctrl_opts[@]}" --array=0-2%3 --wrap="bash $runner/run.sh ctrl"
        sbatch --test-only "${rl_opts[@]}" --array=0-2%3 --wrap="bash $runner/run.sh rl"
        submit sft "${sft_opts[@]}" --array=0-5%3 --wrap="bash $runner/run.sh sft"
        submit ctrl "${ctrl_opts[@]}" --array=0-2%3 --wrap="bash $runner/run.sh ctrl" \
            --dependency="afterok:$(cat "$root/sft.job-id")"
        submit rl "${rl_opts[@]}" --array=0-2%3 --wrap="bash $runner/run.sh rl" \
            --dependency="afterok:$(cat "$root/ctrl.job-id")"
        ;;
    *) exit 2 ;;
esac
