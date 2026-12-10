#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
original=$scratch/cs433-weight-averaging-6a85a28-w51
case ${1:?Pass submit or collect} in
    submit)
        exec 9>"$root/confirm.lock"
        flock -n 9
        test "$original" != "$root" && test ! -e "$root/plan.json"
        sha256sum --quiet -c "$original/source.sha256"
        for file in setup.sh run.sh study.py; do
            cmp "$runner/$file" "$original/runner/$file"
        done
        mkdir -p "$root"/{logs,results,branches} "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
        for item in tokenizer data base_checkpoints; do
            ln -sT "$original/nanochat/$item" "$NANOCHAT_BASE_DIR/$item"
        done
        "$python" "$runner/confirm.py" prepare "$original" "$root"
        sha256sum "$runner/"*.{sh,py} "$root/plan.json" "$original/source.sha256" > "$root/source.sha256"
        submit() {
            local mode=$1 slots=$2 limit=$3 job
            shift 3
            local options=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
                           --array="$slots%6" --time="$limit" --job-name="w51b-$mode"
                           --output="$root/logs/$mode-%A_%a.out" --error="$root/logs/$mode-%A_%a.err"
                           --wrap="bash $runner/run.sh $mode")
            job=$(sbatch --parsable "${options[@]}" "$@")
            [[ ${job%%;*} =~ ^[0-9]+$ ]]
            printf '%s\n' "${job%%;*}" > "$root/$mode.job-id"
            printf '%s %s\n' "$mode" "${job%%;*}"
        }
        submit train 0-5 00:55:00
        submit soup 0-2 00:25:00 --dependency="afterok:$(cat "$root/train.job-id")"
        ;;
    collect)
        sha256sum --quiet -c "$root/source.sha256"
        "$python" "$runner/confirm.py" collect "$original" "$root" | tee "$root/results/CONFIRMATION.md"
        ;;
    *) exit 2 ;;
esac
