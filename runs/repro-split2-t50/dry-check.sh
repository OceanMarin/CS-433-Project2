#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
tmp=$(mktemp -d "$root/dry-check.XXXXXX")
mkdir -p "$tmp/bin" "$tmp/venv/bin"
touch "$tmp/venv/bin/activate"
for command in uv python torchrun; do
    printf '%s\n' '#!/usr/bin/env bash' 'printf "%q " "$(basename "$0")" "$@"' 'printf "\n"' > "$tmp/bin/$command"
    chmod +x "$tmp/bin/$command"
done
paths=(
    configs/data/fullbudget-pretrain.json configs/mixtures/fullbudget-pretrain.json
    runs/sft-redesign/{adapter,boundaries,parent_rows}.py runs/submission-best/train_parent.py
    runs/weight-averaging/{export_split2,soup}.py runs/submission-split2-t50/submission-card.json
    scripts/{prepare_data,tok_train,base_train,chat_sft,evaluate,make_submission}.py
    data/val/{code_val,math_val}.jsonl pyproject.toml uv.lock
)
for path in "${paths[@]}"; do
    test -f "$path"
done
dry_env=(HOME="$tmp" PATH="$tmp/bin:/usr/bin:/bin" UV_PROJECT_ENVIRONMENT="$tmp/venv"
         NANOCHAT_BASE_DIR="$tmp/nanochat" SUBMISSION_DIR="$tmp/submission")
set +e
env -i "${dry_env[@]}" bash runs/experiment-split2-t50.sh > "$root/as-written-dry.log" 2>&1
original_status=$?
set -e
printf 'Original shell dry run exit status: %s\n' "$original_status"
cat "$root/as-written-dry.log"
sed 's/\r$//' runs/experiment-split2-t50.sh > "$tmp/experiment-lf.sh"
env -i "${dry_env[@]}" bash "$tmp/experiment-lf.sh" | tee "$root/dry-command-trace.log"
test "$(wc -l < "$root/dry-command-trace.log")" = 11
if grep -F '/scratch/bche' "$root/dry-command-trace.log" | grep -Fv "$tmp"; then
    echo "Unexpected Kuma-local path in candidate trace" >&2
    exit 1
fi
grep -q 'scripts.prepare_data.*configs/data/fullbudget-pretrain.json' "$root/dry-command-trace.log"
grep -q 'scripts.base_train.*--num-iterations 4737' "$root/dry-command-trace.log"
test "$(grep -c 'scripts/chat_sft.py.*--stop-after 50' "$root/dry-command-trace.log")" = 2
test "$(grep -c 'train_parent.py.*--stop-after 708' "$root/dry-command-trace.log")" = 2
grep -q 'scripts.make_submission.*runs/experiment-split2-t50.sh' "$root/dry-command-trace.log"
if cmp -s runs/experiment.sh runs/experiment-split2-t50.sh; then
    printf '%s\n' "Canonical grader entrypoint matches candidate runner."
else
    printf '%s\n' "Canonical grader entrypoint selects a different recipe."
fi
