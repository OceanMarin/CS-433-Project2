#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$runner")
work=/work/cs-433/team_test/bche
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
w10=/scratch/bche/cs433-pretrain-selection-b151a71
marin=$w2/inputs/marin
repo=$marin/repo
python=$work/CS433-project-build-your-own-llm/.venv/bin/python
protected=$work/cs433-pretrain-selection-b151a71-transfer/protected.json
export NANOCHAT_BASE_DIR=$root/corpus W12_SELECTION_DIR=$root/selection
export PYTHONPATH=$repo:$runner:$runner/upstream CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$root/cache HF_HOME=$root/hf-cache
export HF_HUB_DISABLE_XET=1
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
mkdir -p "$W12_SELECTION_DIR" "$NANOCHAT_BASE_DIR/data"
exec 9>"$root/prepare.lock"
flock -n 9
test ! -e "$root/build.done"
printf '%s  %s\n' b9bd0c641c21cd8ad16a11c52c9b33fd173a91af27c5048a214abe38e13cfab6 "$protected" | sha256sum -c -
for entry in "raw:$w10/corpus/raw" "tokenizer:$w2/corpus/tokenizer"; do
    link=$NANOCHAT_BASE_DIR/${entry%%:*}
    target=${entry#*:}
    test -d "$target"
    ln -sT "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
done
workers=${SLURM_CPUS_PER_TASK:-12}
if [[ ! -s $W12_SELECTION_DIR/selection.json ]]; then
    "$python" "$runner/ablate.py" "$runner/data-config.json" "$protected" \
        "$runner/upstream/w10-selection.json" "$runner/catalog-lock.json" "$W12_SELECTION_DIR" "$workers"
fi
"$python" -m scripts.prepare_data --config "$runner/data-config.json" \
    --only fineweb_selection_markers,fineweb_selection_quality,fineweb_selection_random --num-workers "$workers"
"$python" "$runner/capacity.py" "$NANOCHAT_BASE_DIR" "$protected" > "$root/capacity.json.tmp"
mv -T "$root/capacity.json.tmp" "$root/capacity.json"

cd "$root"
find corpus/data -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
transfer=$HOME/.cs433-transfer/$(basename "$root")
mkdir -p "$transfer"
tar -cf "$transfer/corpus.tar.partial" corpus/data selection/selection.json capacity.json outputs.sha256
mv -T "$transfer/corpus.tar.partial" "$transfer/corpus.tar"
(cd "$transfer" && sha256sum corpus.tar > corpus.tar.sha256.tmp && mv -T corpus.tar.sha256.tmp corpus.tar.sha256)
touch "$root/build.done"
