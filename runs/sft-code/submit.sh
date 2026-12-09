#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/results" "$NANOCHAT_BASE_DIR"/{base_checkpoints,chatsft_checkpoints,data/sft}
exec 9>"$root/submit.lock"
flock -n 9
if [[ ${1:-} == --resume-magicoder ]]; then
    test ! -e "$root/magicoder-job-id"
    test -s "$NANOCHAT_BASE_DIR/data/sft/magicoder_code/manifest.json"
    prep=$(cat "$root/rebuilt-prep-job-id")
    job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
        -t 01:10:00 --time-min=00:40:00 --array=0-5%3 --job-name=sft-code \
        --dependency="afterok:$prep" --kill-on-invalid-dep=yes \
        --output="$root/logs/sft-%A_%a.out" --error="$root/logs/sft-%A_%a.err" \
        --wrap="bash $runner/run.sh")
    printf '%s\n' "${job%%;*}" | tee "$root/magicoder-job-id"
    sha256sum "$root/seeded_sft.py" "$runner/"*.sh "$runner/"*.tsv "$runner/data.json" "$runner/sft_code_filter.py" > "$root/runner.sha256"
    exit 0
fi
test ! -e "$root/job-id"

link_input() {
    ln -sT -- "$1" "$2" 2>/dev/null || test "$(readlink "$2")" = "$1"
}

(cd "$base" && sha256sum -c SHA256SUMS)
sha256sum -c "$runner/protected.sha256" > "$root/protected-check.txt"
for file in tokenizer.pkl token_bytes.pt; do
    cmp "$base/tokenizer/$file" "$control/nanochat/tokenizer/$file"
done
link_input "$control/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
link_input "$base" "$NANOCHAT_BASE_DIR/base_checkpoints/$base_tag"
for name in gsm8k mbpp tinygsm metamathqa; do
    link_input "$control/nanochat/data/sft/$name" "$NANOCHAT_BASE_DIR/data/sft/$name"
done
for seed in 1 2 42; do
    link_input "$control/nanochat/chatsft_checkpoints/seed-$seed" "$NANOCHAT_BASE_DIR/chatsft_checkpoints/seed-$seed"
    test -s "$NANOCHAT_BASE_DIR/chatsft_checkpoints/seed-$seed/meta_000650.json"
done
sha256sum -c "$control/trainer.sha256"
cp "$control/seeded_sft.py" "$root/seeded_sft.py"
sha256sum "$root/seeded_sft.py" "$runner/"*.sh "$runner/"*.tsv "$runner/data.json" "$runner/sft_code_filter.py" > "$root/runner.sha256"
if [[ ! -s $root/prep-job-id ]]; then
    prep=$(sbatch --parsable -A cs-433 --qos=academic -p mig24gb --gres=gpu:1 -N1 -n1 -c4 --mem=12G \
        -t 00:20:00 --job-name=sft-code-data --output="$root/logs/prep-%j.out" --error="$root/logs/prep-%j.err" \
        --wrap="bash $runner/prepare.sh")
    printf '%s\n' "${prep%%;*}" | tee "$root/prep-job-id"
fi
prep=$(cat "$root/prep-job-id")
job=$(sbatch --parsable -A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G \
    -t 01:10:00 --time-min=00:40:00 --array=0-11%6 --job-name=sft-code \
    --dependency="afterok:$prep" --kill-on-invalid-dep=yes \
    --output="$root/logs/sft-%A_%a.out" --error="$root/logs/sft-%A_%a.err" \
    --wrap="bash $runner/run.sh")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
