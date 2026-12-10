#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{logs,results} "$NANOCHAT_BASE_DIR/chatsft_checkpoints"
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.ok"
if [[ ${1:-} == resume-plan ]]; then
    test -s "$root/plan.json"
else
    test ! -e "$root/plan.json"
    sha256sum --quiet -c "$w34/source.sha256"
    sha256sum --quiet -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
    grep -E '/tokenizer/|/data/sft/|model_004737.pt|meta_004737.json' "$w34/inputs.sha256" |
        sha256sum --quiet -c -
    "$python" "$runner/soup.py" "$root" plan "$runner/sft-weights.csv"
fi
for item in tokenizer data; do
    link=$NANOCHAT_BASE_DIR/$item
    [[ -L $link ]] || ln -sT "$w34/nanochat/$item" "$link"
    test "$(readlink "$link")" = "$w34/nanochat/$item"
done
# Hold model RNG fixed while the pinned W5 wrapper still varies its data permutation.
test "$(grep -Ec 'torch(\.cuda)?\.manual_seed\(options\.seed\)' "$w34/shared/w5-trainer.py")" = 2
sed -e 's/torch\.manual_seed(options.seed)/torch.manual_seed(42)/' \
    -e 's/torch\.cuda\.manual_seed(options.seed)/torch.cuda.manual_seed(42)/' \
    "$w34/shared/w5-trainer.py" > "$root/order-trainer.py"
sha256sum "$runner/"*.py "$runner/"*.sh "$repo/scripts/"{chat_sft,evaluate}.py \
    "$w34/shared/"{trainer,w5-trainer}.py "$w27/runner/adapter.py" "$runner/sft-weights.csv" \
    "$root/order-trainer.py" > "$root/source.sha256"
"$python" "$runner/soup.py" "$root" build parent25-s1
"$python" "$runner/soup.py" "$root" verify
"$python" -c 'from nanochat.checkpoint_manager import load_model_spec; import torch; load_model_spec("sft:parent25-s1:0", torch.device("cpu"))'
"$python" "$runner/report.py" "$root"
touch "$root/preflight.ok"
