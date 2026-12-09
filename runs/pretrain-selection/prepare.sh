#!/usr/bin/env bash
set -euo pipefail
umask 077

runner=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$runner")
work=/work/cs-433/team_test/bche
transfer=$work/$(basename "$root")-transfer
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
marin=$w2/inputs/marin
repo=$marin/repo
python=$work/CS433-project-build-your-own-llm/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/corpus W10_SELECTION_DIR=$root/selection
export PYTHONPATH=$repo:$runner CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$root/cache HF_HOME=$root/hf-cache
export HF_HUB_DISABLE_XET=1
test "$(cat "$marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$repo"
(cd "$transfer" && sha256sum -c input.sha256)
mkdir -p "$root/selection" "$NANOCHAT_BASE_DIR/data"
test ! -e "$root/build.done"
ln -sT "$w2/corpus/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer" 2>/dev/null || test -e "$NANOCHAT_BASE_DIR/tokenizer"
workers=${SLURM_CPUS_PER_TASK:-12}
if [[ ! -s $W10_SELECTION_DIR/data-config.json ]]; then
    "$python" "$runner/select.py" rank "$runner/configs/data/pretrain-selection.json" "$transfer" \
        "$w2/corpus" "$W10_SELECTION_DIR" "$workers"
fi
"$python" -m scripts.prepare_data --config "$W10_SELECTION_DIR/data-config.json" \
    --only fineweb_selection_rule,fineweb_selection_model --num-workers "$workers"
"$python" "$runner/capacity.py" "$NANOCHAT_BASE_DIR" "$transfer/protected.json" > "$root/capacity.json"

cd "$root"
find corpus/data -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
bundle=(corpus/data selection/selection.json selection/data-config.json capacity.json outputs.sha256)
tar -cf "$transfer/corpus.tar.partial" "${bundle[@]}"
mv -T "$transfer/corpus.tar.partial" "$transfer/corpus.tar"
(cd "$transfer" && sha256sum corpus.tar > corpus.tar.sha256)
touch "$root/build.done"
