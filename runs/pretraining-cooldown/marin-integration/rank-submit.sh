#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

ranking=$root/ranking
matrix=/scratch/bche/cs433-pretraining-matrix-lr-a5c7c4a/lr-001
factorial=/scratch/bche/cs433-pretraining-factorial-a5c7c4a/60-40-0
fineweb=/scratch/bche/results/checkpoints/refinement/pre2457_sft147/base

mkdir -p "$ranking"/{logs,nanochat/base_checkpoints}
exec 9>"$ranking/submit.lock"
flock -n 9
for link in "repo:$repo" "fingerprints.json:$root/fingerprints.json" \
    "nanochat/data:$NANOCHAT_BASE_DIR/data" "nanochat/tokenizer:$NANOCHAT_BASE_DIR/tokenizer" \
    "nanochat/base_checkpoints/fw60fm40-lr001:$matrix/base_checkpoints/d12" \
    "nanochat/base_checkpoints/fw60fm40-lr002:$factorial/base_checkpoints/d12" \
    "nanochat/base_checkpoints/fineweb:$fineweb"; do
    name=$ranking/${link%%:*}
    path=${link#*:}
    ln -sT -- "$path" "$name" 2>/dev/null || test "$(readlink "$name")" = "$path"
done

if [[ ! -s $ranking/preflight.json ]]; then
    (cd "$fineweb" && sha256sum -c SHA256SUMS)
    for arm in "$matrix" "$factorial"; do
        grep -E '/base_checkpoints/d12/(model_002457.pt|meta_002457.json)$' "$arm/checkpoints.sha256" | sha256sum -c -
        for file in tokenizer.pkl token_bytes.pt; do cmp "$arm/tokenizer/$file" "$fineweb/tokenizer/$file"; done
    done
    "$venv/bin/python" "$root/rank_verify.py" budget "$ranking"
fi

case "${1:-}" in
    1,2) tasks=1,2; receipt=$ranking/standard-job-id ;;
    0)
        tasks=0
        receipt=$ranking/lr001-job-id
        case "${2:-}" in pin|inherit) printf '%s\n' "$2" > "$ranking/lr001-policy" ;; *) exit 2 ;; esac
        ;;
    *) exit 2 ;;
esac
test ! -e "$receipt"
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N 1 -n 1 -c 8 --mem=40G \
    -t 01:00:00 --time-min=00:20:00 --array="$tasks" --job-name=marin-rank \
    --output="$ranking/logs/sft-%A_%a.out" --error="$ranking/logs/sft-%A_%a.err" \
    --wrap="bash $root/rank-launch.sh")
printf '%s\n' "${job%%;*}" | tee "$receipt"
