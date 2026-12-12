#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

case ${1:?Pass prepare, run, or submit} in
    prepare)
        sed -i 's/\r$//' "$runner/extend_code.py" "$runner/extend_code.sh"
        sha256sum --quiet -c "$root/inputs.sha256"
        test ! -e "$root/extend-plan.json"
        "$python" "$runner/extend_code.py" "$root" prepare
        sha256sum "$runner/extend_code.py" "$runner/extend_code.sh" "$root/extend-plan.json" \
            "$root/source.sha256" > "$root/extend.sha256"
        bash -n "$runner/extend_code.sh"
        ;;
    run)
        sha256sum --quiet -c "$root/extend.sha256"
        sha256sum --quiet -c "$root/source.sha256"
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        mode=${2:?Pass sft, ctrl, or rl}
        slot=${SLURM_ARRAY_TASK_ID:?}
        exec 9>"$root/logs/ext-${mode}-${slot}.lock"
        flock -n 9
        "$python" "$runner/extend_code.py" "$root" "$mode" "$slot"
        ;;
    submit)
        sha256sum --quiet -c "$root/extend.sha256"
        exec 8>"$root/extend-submit.lock"
        flock -n 8
        submit_ext() {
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
        sbatch --test-only "${sft_opts[@]}" --array=0-7%6 --wrap="bash $runner/extend_code.sh run sft"
        sbatch --test-only "${ctrl_opts[@]}" --array=0-3%6 --wrap="bash $runner/extend_code.sh run ctrl"
        sbatch --test-only "${rl_opts[@]}" --array=0-3%6 --wrap="bash $runner/extend_code.sh run rl"
        submit_ext ext-sft "${sft_opts[@]}" --array=0-7%6 --wrap="bash $runner/extend_code.sh run sft"
        submit_ext ext-ctrl "${ctrl_opts[@]}" --array=0-3%6 --wrap="bash $runner/extend_code.sh run ctrl" \
            --dependency="afterok:$(cat "$root/ext-sft.job-id")"
        submit_ext ext-rl "${rl_opts[@]}" --array=0-3%6 --wrap="bash $runner/extend_code.sh run rl" \
            --dependency="afterok:$(cat "$root/ext-ctrl.job-id")"
        ;;
    rerun-r05)
        sed -i 's/\r$//' "$runner/extend_code.py" "$runner/extend_code.sh" "$runner/collect_all.py"
        sha256sum --quiet -c "$root/inputs.sha256"
        test -f "$root/results/no-rl-control-r05.done"
        rm -rf "$root/runs/soup-then-rl-code-r05" "$root/results/soup-then-rl-code-r05"*
        sha256sum "$runner/extend_code.py" "$runner/extend_code.sh" "$runner/collect_all.py" \
            "$root/extend-plan.json" "$root/source.sha256" > "$root/extend.sha256"
        sha256sum --quiet -c "$root/extend.sha256"
        bash -n "$runner/extend_code.sh"
        if [[ -f "$root/ext-rl.job-id" ]]; then
            mv "$root/ext-rl.job-id" "$root/ext-rl.job-id.superseded-r05"
        fi
        rl_6h_opts=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -c8 --mem=40G --time=06:00:00)
        sbatch --test-only "${rl_6h_opts[@]}" --array=1 --wrap="bash $runner/extend_code.sh run rl-final-only"
        job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s -N1 -n1 --job-name="w53-ext-rl-r05" \
            --output="$root/logs/ext-rl-r05-%A_%a.out" --error="$root/logs/ext-rl-r05-%A_%a.err" \
            "${rl_6h_opts[@]}" --array=1 --wrap="bash $runner/extend_code.sh run rl-final-only")
        job=${job%%;*}
        printf '%s\n' "$job" > "$root/ext-rl-r05.job-id"
        printf 'ext-rl-r05 %s\n' "$job"
        ;;
    *) exit 2 ;;
esac
