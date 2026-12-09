#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/eval-job-id"
mkdir -p "$root/logs" "$root/nanochat"
for item in data tokenizer; do
    link=$root/nanochat/$item
    if [[ ! -L $link ]]; then ln -sT "$full/corpus/$item" "$link"; fi
    test "$(readlink "$link")" = "$full/corpus/$item"
done

"$python" "$runner/verify_base.py" pre "$root" "$full" "$control_base"
sha256sum -c "$control/trainer.sha256"
"$python" "$control/runner/adapt_seed.py" scripts/chat_sft.py "$root/seeded_sft.py"
cmp "$root/seeded_sft.py" "$control/seeded_sft.py"
sha256sum "$repo/scripts/chat_sft.py" "$control/runner/adapt_seed.py" "$root/seeded_sft.py" \
    "$full/seed-study/runner/heldout_bpb.py" "$full/seed-study/heldout-bpb.json" > "$root/inputs.sha256"

common=(-A cs-433 --qos=academic -p l40s -N1 -n1)
pre=(--gres=gpu:4 -c32 -t 03:00:00 --time-min=02:20:00 --job-name=w2c-fineweb-pre
     --output="$root/logs/pre-%j.log" --wrap="bash $runner/pretrain.sh")
eval_args=(--gres=gpu:1 -c8 --mem=40G -t 00:40:00 --time-min=00:22:00 --array=0-3
           --job-name=w2c-sl192-bpb --output="$root/logs/eval-%A_%a.log" --wrap="bash $runner/evaluate.sh")
sbatch --test-only "${common[@]}" "${eval_args[@]}"
if [[ -s $root/pretrain-job-id ]]; then
    pre_job=$(cat "$root/pretrain-job-id")
else
    sbatch --test-only "${common[@]}" "${pre[@]}"
    receipt=$(sbatch --parsable "${common[@]}" "${pre[@]}")
    pre_job=${receipt%%;*}
    printf '%s\n' "$pre_job" | tee "$root/pretrain-job-id"
fi
receipt=$(sbatch --parsable "${common[@]}" "${eval_args[@]}" --dependency="afterok:$pre_job" --kill-on-invalid-dep=yes)
printf '%s\n' "${receipt%%;*}" | tee "$root/eval-job-id"
