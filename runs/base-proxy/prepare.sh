#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
mkdir -p "$root/scores" "$root/logs" "$root/nanochat"
exec 8>"$root/prepare.lock"
flock -n 8
test ! -e "$root/preflight.json"
for script in "$runner/"*.sh; do bash -n "$script"; done
printf '%s  %s\n' \
  38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459 "$tokenizer/tokenizer.pkl" \
  39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996 "$tokenizer/token_bytes.pt" | sha256sum -c -
"$python" -c 'import json, pathlib, sys; a, b = map(pathlib.Path, sys.argv[1:]); files = ("math_val.jsonl", "code_val.jsonl"); read = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]; assert all(read(a / name) == read(b / name) for name in files)' "$suite" "$root/validation"
test "$(git -C "$repo" rev-parse HEAD)" = d7ad205332302038d7e8affea086408a829e0bb3
sha256sum "$runner/"*.py "$runner/"*.sh "$repo/nanochat/"{gpt,engine,checkpoint_manager,tokenizer}.py \
  "$repo/tasks/eval_suite.py" > "$root/source.sha256"
"$python" "$runner/prepare.py" "$root" "$final/nanochat/data/sft" "$w2/data" "$suite" "$tokenizer" \
  "$cold/nanochat/base_checkpoints/d14/model_004737.pt" > "$root/preflight.tmp"
sha256sum "$root/probes.json" "$root/inventory.json" "$root/checkpoints.csv" "$root/base-weights.sha256" \
  "$root/targets.json" > "$root/inputs.sha256"
mv "$root/preflight.tmp" "$root/preflight.json"
cat "$root/preflight.json"
