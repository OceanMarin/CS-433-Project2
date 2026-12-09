#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
rl=/scratch/bche/cs433-rl-scout-f9839b8/nanochat/data/rl
mkdir -p "$NANOCHAT_BASE_DIR/data/sft" "$root/rl-audit-view/nanochat/data"

link() {
    local target=$1 name=$2
    test -e "$target"
    ln -sT -- "$target" "$name" 2>/dev/null || test "$(readlink "$name")" = "$target"
}

link "$final/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer"
for source in "$final/nanochat/data/sft/"*; do
    link "$source" "$NANOCHAT_BASE_DIR/data/sft/$(basename "$source")"
done
link "$rl" "$root/rl-audit-view/nanochat/data/sft"

for name in audit replay-all rl-audit rl-replay-all; do
    case "$name" in
        rl-*) view=$root/rl-audit-view ;;
        *) view=$root ;;
    esac
    case "$name" in
        *replay*) "$python" "$runner/replay_all.py" "$view" > "$root/$name.tmp" ;;
        *) "$python" "$runner/audit.py" "$view" "$final" > "$root/$name.tmp" ;;
    esac
    mv "$root/$name.tmp" "$root/$name.json"
done
