#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/train-job-id"
mkdir -p "$root/logs" "$NANOCHAT_BASE_DIR/base_checkpoints" "$work/marin-integration-9796ab9"
ln -sT -- "$root" "$work/marin-integration-9796ab9/experiment" 2>/dev/null ||
    test "$(readlink "$work/marin-integration-9796ab9/experiment")" = "$root"

(cd "$shared" && sha256sum -c SHA256SUMS)
(cd "$reference" && sha256sum -c SHA256SUMS)
for file in tokenizer.pkl token_bytes.pt; do cmp "$shared/tokenizer/$file" "$reference/tokenizer/$file"; done
for entry in "$NANOCHAT_BASE_DIR/tokenizer:$shared/tokenizer" \
    "$NANOCHAT_BASE_DIR/base_checkpoints/bche_fm40_cp40_cd25_pre2457:$shared" \
    "$NANOCHAT_BASE_DIR/base_checkpoints/bche_pre2394:$reference"; do
    target=${entry%%:*}
    link=${entry#*:}
    ln -sT -- "$link" "$target" 2>/dev/null || test "$(readlink "$target")" = "$link"
done
"$venv/bin/python" "$root/verify.py" budget "$root"

dependency=()
if [[ ! -s $root/fingerprints.json ]]; then
    if [[ -s $root/prep-job-id ]]; then
        prep=$(cat "$root/prep-job-id")
    else
        prep=$(sbatch --parsable -A cs-433 --qos=academic -p mig24gb --gres=gpu:1 -c 4 --mem=23000M \
            -t 00:35:00 --time-min=00:15:00 --job-name=marin-data --output="$root/logs/prep-%j.out" \
            --wrap="bash $root/prepare.sh")
        prep=${prep%%;*}
        printf '%s\n' "$prep" | tee "$root/prep-job-id"
    fi
    dependency=(--dependency="afterok:$prep" --kill-on-invalid-dep=yes)
fi
training=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N 1 -n 1 -c 8 --mem=40G \
    -t 01:00:00 --time-min=00:20:00 --array=0-1 --job-name=marin-sft --output="$root/logs/sft-%A_%a.out" \
    --error="$root/logs/sft-%A_%a.err" "${dependency[@]}" --wrap="bash $root/run.sh")
printf '%s\n' "${training%%;*}" | tee "$root/train-job-id"
