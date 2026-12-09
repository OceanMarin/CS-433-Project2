#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
original=${1:?Pass the original W38 scratch root}
test "$(realpath "$original")" != "$root"
mkdir -p "$root"/{logs,runs}
exec 8>"$root/supplement.lock"
flock -n 8

if [[ ! -s $root/preflight.json ]]; then
    sha256sum --quiet -c "$original/source.sha256"
    sha256sum --quiet -c "$original/inputs.sha256"
    for item in nanochat selection shared; do
        ln -sT "$original/$item" "$root/$item" 2>/dev/null || test "$(readlink "$root/$item")" = "$original/$item"
    done
    "$python" "$runner/report.py" supplement "$root" "$original" > "$root/preflight.tmp"
    mv "$root/preflight.tmp" "$root/preflight.json"
    printf '%s\n' "$original" > "$root/original-root"
    sha256sum "$repo"/scripts/{chat_sft,evaluate}.py "$repo/nanochat/gpt.py" \
        "$runner/"*.py "$runner/"*.sh "$root/shared/"*.py "$root/preflight.json" \
        "$root/selection/512.json" "$original/preflight.json" > "$root/source.sha256"
fi
test "$(cat "$root/original-root")" = "$original"
sha256sum --quiet -c "$root/source.sha256"
probe=$(cat "$original/probe.job-id")
[[ $probe =~ ^[0-9]+$ ]]
for base in w2 s123; do
    case "$base" in
        w2) slots=0-5 ;;
        s123) slots=6-11 ;;
    esac
    receipt=$root/$base.job-id
    if [[ -s $receipt ]]; then
        read -r job < "$receipt"
        [[ $job =~ ^[0-9]+$ ]]
    else
        options=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --mem=40G --gres=gpu:1
                 -t 03:00:00 --array="$slots%2" --job-name="w38-reference-$base"
                 --dependency="afterok:$probe" --kill-on-invalid-dep=yes
                 --output="$root/logs/$base-%A_%a.log" --wrap="bash $runner/run.sh supplement")
        sbatch --test-only "${options[@]}"
        job=$(sbatch --parsable "${options[@]}")
        job=${job%%;*}
        [[ $job =~ ^[0-9]+$ ]]
        printf '%s\n' "$job" > "$receipt"
    fi
    printf '%s %s\n' "$base" "$job"
done
