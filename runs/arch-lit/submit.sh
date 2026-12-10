#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"

submit() {
    local slot=$1 part=$2 job
    shift 2
    local receipt=$root/$slot-job-id
    if [[ ! -s $receipt ]]; then
        local common=(-A cs-433 --qos=academic -p "$part" -N1 -n1)
        sbatch --test-only "${common[@]}" "$@" >&2
        job=$(sbatch --parsable "${common[@]}" "$@")
        printf '%s\n' "${job%%;*}" > "$receipt"
    fi
    cat "$receipt"
}

mode=${1:-all}
if [[ $mode == stage-b ]]; then
    if [[ ! -s $root/gate.json ]]; then
        "$python" "$runner/verify.py" gate "$root" > "$root/gate.json.tmp"
        mv "$root/gate.json.tmp" "$root/gate.json"
    fi
    read -r -a stage_b_arms <<< "$("$python" "$runner/verify.py" passing "$root")"
    if [[ ${#stage_b_arms[@]} -eq 0 ]]; then
        printf 'No candidate passed the Stage A gate; Stage B skipped.\n'
        exit 0
    fi
    sft_jobs=()
    for arm in "${stage_b_arms[@]}"; do
        full=$(submit "full-$arm" l40s --gres=gpu:4 -c32 -t 04:30:00 --job-name="w47-full-$arm" \
            --output="$root/logs/full-$arm-%j.log" --wrap="bash $runner/run.sh full $arm")
        printf 'full %s %s\n' "$arm" "$full"
        sft=$(submit "sft-$arm" l40s --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%3 \
            --job-name="w47-sft-$arm" --dependency="afterok:$full" --kill-on-invalid-dep=yes \
            --output="$root/logs/sft-$arm-%A_%a.log" --wrap="bash $runner/sft.sh $arm initial")
        printf 'sft %s %s\n' "$arm" "$sft"
        sft_jobs+=("$sft")
    done
    dep=$(IFS=:; echo "${sft_jobs[*]}")
    sft_gate=$(submit sft-gate mig12gb --gres=gpu:1 -c2 --mem=8G -t 00:05:00 --job-name=w47-sft-gate \
        --dependency="afterok:$dep" --kill-on-invalid-dep=yes \
        --output="$root/logs/sft-gate-%j.log" --wrap="bash $runner/submit.sh sft-extend")
    printf 'sft-gate %s\n' "$sft_gate"
    exit 0
fi

if [[ $mode == sft-retry ]]; then
    test -s "$root/gate.json"
    read -r -a stage_b_arms <<< "$("$python" "$runner/verify.py" passing "$root")"
    sft_jobs=()
    for arm in "${stage_b_arms[@]}"; do
        test -e "$root/full/$arm/base.done"
        sft=$(submit "sft-$arm-r2" l40s --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%3 \
            --job-name="w47-sft-$arm" \
            --output="$root/logs/sft-$arm-r2-%A_%a.log" --wrap="bash $runner/sft.sh $arm initial")
        printf 'sft-retry %s %s\n' "$arm" "$sft"
        sft_jobs+=("$sft")
    done
    dep=$(IFS=:; echo "${sft_jobs[*]}")
    sft_gate=$(submit sft-gate mig12gb --gres=gpu:1 -c2 --mem=8G -t 00:05:00 --job-name=w47-sft-gate \
        --dependency="afterok:$dep" --kill-on-invalid-dep=yes \
        --output="$root/logs/sft-gate-%j.log" --wrap="bash $runner/submit.sh sft-extend")
    printf 'sft-gate %s\n' "$sft_gate"
    exit 0
fi

if [[ $mode == sft-extend ]]; then
    if [[ ! -s $root/sft-gate.json ]]; then
        "$python" "$runner/verify.py" sft-gate "$root" > "$root/sft-gate.json.tmp"
        mv "$root/sft-gate.json.tmp" "$root/sft-gate.json"
    fi
    read -r -a extend_arms <<< "$("$python" "$runner/verify.py" sft-extend-arms "$root")"
    if [[ ${#extend_arms[@]} -eq 0 ]]; then
        printf 'No candidate cleared the +1.0 pp tail-25 gate; seeds 3,4,5 skipped.\n'
        exit 0
    fi
    for arm in "${extend_arms[@]}"; do
        ext=$(submit "sft-ext-$arm" l40s --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%3 \
            --job-name="w47-sft-ext-$arm" \
            --output="$root/logs/sft-ext-$arm-%A_%a.log" --wrap="bash $runner/sft.sh $arm extend")
        printf 'sft-extend %s %s\n' "$arm" "$ext"
    done
    exit 0
fi

pilot=$(submit pilot l40s --gres=gpu:4 -c32 --array=0-3%2 -t 01:30:00 --job-name=w47-pilot \
    --output="$root/logs/pilot-%A_%a.log" --wrap="bash $runner/run.sh pilot")
printf 'pilot %s\n' "$pilot"
if [[ $mode == pilot ]]; then
    exit 0
fi
gate=$(submit gate mig12gb --gres=gpu:1 -c2 --mem=8G -t 00:05:00 --job-name=w47-gate \
    --dependency="afterok:$pilot" --kill-on-invalid-dep=yes \
    --output="$root/logs/gate-%j.log" --wrap="bash $runner/submit.sh stage-b")
printf 'gate %s\n' "$gate"
