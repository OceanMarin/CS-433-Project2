#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
repo=$w2/inputs/marin/repo
python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/corpus W18_SELECTION_DIR=$root/selection
export PYTHONPATH=$repo:$runner CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/hf-cache
test "$(cat "$w2/inputs/marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
mkdir -p "$W18_SELECTION_DIR" "$NANOCHAT_BASE_DIR"
exec 9>"$root/prepare.lock"
flock -n 9
cd "$repo"
for entry in raw tokenizer; do
    target=$w2/corpus/$entry
    test -d "$target"
    ln -sT "$target" "$NANOCHAT_BASE_DIR/$entry" 2>/dev/null || \
        test "$(readlink "$NANOCHAT_BASE_DIR/$entry")" = "$target"
done
reference=$root/references
printf '%s  %s\n' \
    ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f "$reference/mbpp.jsonl" \
    b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef "$reference/HumanEval.jsonl.gz" \
    af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63 "$reference/MbppPlus.jsonl.gz" \
    272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101 "$reference/HumanEvalPlus.jsonl.gz" \
    b9bd0c641c21cd8ad16a11c52c9b33fd173a91af27c5048a214abe38e13cfab6 "$reference/protected.json" | sha256sum -c -
workers=${SLURM_CPUS_PER_TASK:-8}
raw=$NANOCHAT_BASE_DIR/raw/codeparrot--codeparrot-clean/default/train
shards=("$raw"/0000{0,1,2,3,4,5,6,7}.parquet)
if [[ ! -s $W18_SELECTION_DIR/selection.json ]]; then
    "$python" "$runner/code_selection.py" --validation data/val/code_val.jsonl \
        --mbpp "$reference/mbpp.jsonl" --humaneval "$reference/HumanEval.jsonl.gz" \
        --mbpp-plus "$reference/MbppPlus.jsonl.gz" --humaneval-plus "$reference/HumanEvalPlus.jsonl.gz" \
        --protected "$reference/protected.json" --output "$W18_SELECTION_DIR" \
        --workers "$workers" "${shards[@]}"
fi
transfer=$HOME/.cs433-transfer/$(basename "$root")
fineweb_val=$w2/corpus/data/fineweb/val
if [[ ! -d $fineweb_val ]]; then
    fineweb_val=$transfer/fineweb-val
    (cd "$fineweb_val" && sha256sum -c files.sha256)
fi
"$python" "$runner/build.py" --reference "$w2/corpus/data" --fineweb-val "$fineweb_val" \
    --fixture "$reference/protected.json" --config "$runner/data-config.json" \
    --output "$W18_SELECTION_DIR" --workers "$workers"
"$python" "$runner/capacity.py" "$W18_SELECTION_DIR" "$workers"
cd "$root"
find corpus/data -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
mkdir -p "$transfer"
tar -cf "$transfer/corpus.tar.partial" corpus/data outputs.sha256 \
    selection/selection.json selection/capacity.json selection/samples.json
mv -T "$transfer/corpus.tar.partial" "$transfer/corpus.tar"
(cd "$transfer" && sha256sum corpus.tar > corpus.tar.sha256.tmp && mv -T corpus.tar.sha256.tmp corpus.tar.sha256)
touch "$root/build.done"
