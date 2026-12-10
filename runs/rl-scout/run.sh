#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
test -f "$root/prepared"
seed=${1:?SFT seed required}
arm=${2:?Arm required}
case "$arm" in
    a) math=2e7; code=0; every=60 ;;
    b) math=0; code=2e7; every=60 ;;
    c) math=2e7; code=2e7; every=120 ;;
    d) math=6e7; code=6e7; every=360 ;;
    *) exit 2 ;;
esac
tag=t-s$seed
export NANOCHAT_BASE_DIR=$root/arms/$arm/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"
for folder in chatsft_checkpoints data tokenizer; do
    ln -sT "$root/nanochat/$folder" "$NANOCHAT_BASE_DIR/$folder" 2>/dev/null ||
        test "$(readlink "$NANOCHAT_BASE_DIR/$folder")" = "$root/nanochat/$folder"
done
test ! -e "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag"
nvidia-smi --query-gpu=name,driver_version --format=csv
printf 'SCOUTING ONLY: arm %s, starting tag %s:75, training above 3e18 FLOPs\n' "$arm" "$tag"
"$python" -m scripts.chat_rl --model-tag "$tag" --model-step 75 \
    --math-tokens "$math" --code-tokens "$code" --save-every "$every"
steps=$("$python" "$runner/select_steps.py" "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$tag" "$math" "$code")
for step in $steps; do
    stem=$root/results/$arm-s$seed-$step
    "$python" "$parent/shared/w5-capture.py" --model "rl:$tag:$step" \
        --output "$stem.json" --save-outputs "$stem.predictions.jsonl" --diagnostics "$stem.calls.json"
done
printf '%s\n' "$steps" > "$root/results/$arm-s$seed.steps"
