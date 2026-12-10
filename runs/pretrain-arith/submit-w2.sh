#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/logs" "$root/shared" "$root/d14/nanochat/base_checkpoints"
exec 9>"$root/submit-w2.lock"
flock -n 9
if [[ -s $root/w2-job-id ]]; then
    cat "$root/w2-job-id"
    exit
fi

sha256sum -c "$w10b/source.sha256"
cp "$w10b/shared/"*.py "$root/shared/"
cp "$w10b/runner/verify.py" "$runner/verify.py"
cp "$w10b/preflight.json" "$root/preflight.json"
sed -e 's/^seeds=(1 2 42)$/seeds=(3 4)/' \
    -e 's/^arm=.*$/arm=${arms[0]}/' -e 's/^seed=.*$/seed=${seeds[index]}/' \
    "$w10b/runner/sft.sh" > "$runner/sft-w2.sh"
grep -Fx 'seeds=(3 4)' "$runner/sft-w2.sh"

base=$w2/d14/nanochat/base_checkpoints/d14
test -s "$base/model_004737.pt"
cp "$base/meta_004737.json" "$root/d14/base.json"
for link in "base_checkpoints/d14:$base" "data:$w2/corpus/data" "tokenizer:$w2/corpus/tokenizer"; do
    target=${link#*:}
    dest=$root/d14/nanochat/${link%%:*}
    test -e "$target"
    ln -sT "$target" "$dest" 2>/dev/null || test "$(readlink "$dest")" = "$target"
done
touch "$root/d14/base.done"
sha256sum "$repo/scripts/chat_sft.py" "$repo/nanochat/gpt.py" "$root/shared/"*.py \
    "$runner/setup.sh" "$runner/verify.py" "$runner/sft-w2.sh" > "$root/source.sha256"

args=(-A cs-433 --qos=academic -p l40s -N1 -n1 -c8 --mem=40G -t 01:15:00
      --gres=gpu:1 --array=0-1 --job-name=w17-w2-sft --output="$root/logs/w2-%A_%a.log"
      --export=ALL,W17_ARM=d14 --wrap="bash $runner/sft-w2.sh")
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/w2-job-id"
