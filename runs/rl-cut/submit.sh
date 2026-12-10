#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/setup.sh"
test -s "$root/preflight.json"
sha256sum --quiet -c "$root/source.sha256"
exec 8>"$root/submit.lock"
flock -n 8

common=(-A cs-433 --qos=academic -p l40s -N1 -n1)

submit() {
    local slot=$1 job
    shift
    local receipt=$root/$slot.job-id
    if [[ -s $receipt ]]; then
        cat "$receipt"
        return
    fi
    if [[ ${SUBMIT_TEST_ONLY:-0} == 1 ]]; then
        sbatch --test-only "${common[@]}" "$@" >&2
    fi
    job=$(sbatch --parsable "${common[@]}" "$@")
    [[ ${job%%;*} =~ ^[0-9]+$ ]]
    printf '%s\n' "${job%%;*}" > "$receipt"
    cat "$receipt"
}

if [[ ${1:-} == --test-only ]]; then
    sbatch --test-only "${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:30:00 \
        --array=0-2%6 --job-name=w55-c10-sft --output="$root/logs/c10-sft-%A_%a.log" \
        --wrap="bash $runner/run.sh sft cut10"
    sbatch --test-only "${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 24:00:00 \
        --array=0-8%6 --job-name=w55-c10-rl --output="$root/logs/c10-rl-%A_%a.log" \
        --wrap="bash $runner/run.sh rl cut10"
    sbatch --test-only "${common[@]}" --gres=gpu:1 -c2 --mem=8G -t 00:05:00 \
        --job-name=w55-gate --output="$root/logs/gate-%j.log" \
        --wrap="bash $runner/run.sh gate"
    sbatch --test-only "${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 01:30:00 \
        --array=0-2%6 --job-name=w55-c20-sft --output="$root/logs/c20-sft-%A_%a.log" \
        --wrap="bash $runner/run.sh sft cut20"
    sbatch --test-only "${common[@]}" --gres=gpu:1 -c8 --mem=40G -t 48:00:00 \
        --array=0-8%6 --job-name=w55-c20-rl --output="$root/logs/c20-rl-%A_%a.log" \
        --wrap="bash $runner/run.sh rl cut20"
    exit 0
fi

c10_sft=$(submit cut10-sft --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%6 \
    --job-name=w55-c10-sft --output="$root/logs/c10-sft-%A_%a.log" \
    --wrap="bash $runner/run.sh sft cut10")
printf 'cut10-sft %s\n' "$c10_sft"

c10_rl=$(submit cut10-rl --gres=gpu:1 -c8 --mem=40G -t 24:00:00 --array=0-8%6 \
    --dependency="afterok:$c10_sft" --kill-on-invalid-dep=yes \
    --job-name=w55-c10-rl --output="$root/logs/c10-rl-%A_%a.log" \
    --wrap="bash $runner/run.sh rl cut10")
printf 'cut10-rl %s\n' "$c10_rl"

gate=$(submit gate --gres=gpu:1 -c2 --mem=8G -t 00:05:00 \
    --dependency="afterok:$c10_rl" --kill-on-invalid-dep=yes \
    --job-name=w55-gate --output="$root/logs/gate-%j.log" \
    --wrap="bash $runner/run.sh gate")
printf 'gate %s\n' "$gate"

c20_sft=$(submit cut20-sft --gres=gpu:1 -c8 --mem=40G -t 01:30:00 --array=0-2%6 \
    --dependency="afterok:$gate" --kill-on-invalid-dep=yes \
    --job-name=w55-c20-sft --output="$root/logs/c20-sft-%A_%a.log" \
    --wrap="bash $runner/run.sh sft cut20")
printf 'cut20-sft %s\n' "$c20_sft"

c20_rl=$(submit cut20-rl --gres=gpu:1 -c8 --mem=40G -t 48:00:00 --array=0-8%6 \
    --dependency="afterok:$c20_sft" --kill-on-invalid-dep=yes \
    --job-name=w55-c20-rl --output="$root/logs/c20-rl-%A_%a.log" \
    --wrap="bash $runner/run.sh rl cut20")
printf 'cut20-rl %s\n' "$c20_rl"
