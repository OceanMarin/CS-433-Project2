#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/results" "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints,data/sft}
exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/broad-job-id"
sha256sum -c "$previous/runner/protected.sha256" > "$root/protected-check.txt"
sha256sum -c "$previous/runner.sha256" > "$root/w6-input-check.txt"
(cd "$base" && sha256sum -c SHA256SUMS)

link_input() {
    ln -sT -- "$1" "$2" 2>/dev/null || test "$(readlink "$2")" = "$1"
}
link_input "$previous/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
link_input "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag"
link_input "$previous/nanochat/task_data" "$NANOCHAT_BASE_DIR/task_data"
for name in gsm8k mbpp tinygsm metamathqa magicoder_code; do
    link_input "$previous/nanochat/data/sft/$name" "$NANOCHAT_BASE_DIR/data/sft/$name"
done
for seed in 1 2 42; do
    link_input "$previous/nanochat/chatsft_checkpoints/magicoder-64-s$seed" \
        "$NANOCHAT_BASE_DIR/chatsft_checkpoints/magicoder-64-s$seed"
done
"$python" "$runner/adapt_fixed.py" "$previous/seeded_sft.py" "$root/fixed_sft.py"
"$python" "$root/fixed_sft.py" --help > "$root/trainer-help.txt"
grep -q -- '--fixed-steps' "$root/trainer-help.txt"
sha256sum "$runner/"*.sh "$runner/"*.py "$runner/data.json" "$root/fixed_sft.py" \
    "$diagnosis/raw.py" "$diagnosis/analyze_raw.py" > "$root/runner.sha256"
gpu_args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
    -t 01:00:00 --time-min=00:25:00 --array=0-2%3)
if [[ ! -s $root/control-job-id ]]; then
    jobs=$(sbatch --parsable "${gpu_args[@]}" --job-name=w6b-control --output="$root/logs/%A_%a.out" \
        --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh control-939")
    printf '%s\n' "${jobs%%;*}" | tee "$root/control-job-id"
fi
if [[ ! -s $root/prep-job-id ]]; then
    jobs=$(sbatch --parsable -A cs-433 --qos=academic -p mig24gb --gres=gpu:1 -N1 -n1 -c4 --mem=12G \
        -t 00:20:00 --job-name=w6b-data --output="$root/logs/prep-%j.out" --error="$root/logs/prep-%j.err" \
        --wrap="bash $runner/prepare.sh")
    printf '%s\n' "${jobs%%;*}" | tee "$root/prep-job-id"
fi
prep=$(cat "$root/prep-job-id")
jobs=$(sbatch --parsable "${gpu_args[@]}" --job-name=w6b-broad --dependency="afterok:$prep" --kill-on-invalid-dep=yes \
    --output="$root/logs/%A_%a.out" --error="$root/logs/%A_%a.err" --wrap="bash $runner/run.sh magicoder-broad")
printf '%s\n' "${jobs%%;*}" | tee "$root/broad-job-id"
