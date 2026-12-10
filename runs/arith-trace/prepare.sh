#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root"/{logs,traces,census} "$NANOCHAT_BASE_DIR"
ln -sT "$final/nanochat/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer" 2>/dev/null ||
    test "$(readlink "$NANOCHAT_BASE_DIR/tokenizer")" = "$final/nanochat/tokenizer"
ln -sT "$final/nanochat/data" "$NANOCHAT_BASE_DIR/data" 2>/dev/null ||
    test "$(readlink "$NANOCHAT_BASE_DIR/data")" = "$final/nanochat/data"
sha256sum --quiet -c /scratch/bche/cs433-sft-schedule-9796ab9/runner/protected.sha256
"$python" "$runner/manifest.py" "$runner/sft-weights.csv" > "$root/checkpoints.tmp"
test "$(wc -l < "$root/checkpoints.tmp")" -eq 26
"$python" -c 'import replay; from nanochat.engine import Engine; from types import SimpleNamespace; lm = SimpleNamespace(_engine=Engine(None, None)); replay.instrument_engine(lm)'
sha256sum "$runner/replay.py" "$runner/run.sh" "$repo/nanochat/engine.py" \
    "$repo/scripts/evaluate.py" "$repo/solvers/default.py" "$repo/data/val/"*.jsonl > "$root/source.tmp"
mv "$root/checkpoints.tmp" "$root/checkpoints.tsv"
sha256sum "$root/checkpoints.tsv" >> "$root/source.tmp"
mv "$root/source.tmp" "$root/source.sha256"
