#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
w10=/scratch/bche/cs433-pretrain-selection-b151a71
repo=$w2/inputs/marin/repo
python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/corpus W17_SELECTION_DIR=$root/selection
export PYTHONPATH="$runner:$repo" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
workers=${SLURM_CPUS_PER_TASK:-20}
mkdir -p "$NANOCHAT_BASE_DIR" "$W17_SELECTION_DIR"
exec 9>"$root/build.lock"
flock -n 9
cd "$repo"

for catalog in HuggingFaceFW--fineweb/sample-10BT/train HuggingFaceTB--finemath/finemath-4plus/train; do
    mkdir -p "$NANOCHAT_BASE_DIR/raw/$catalog"
    for cache in "$w10/corpus" "$w2/corpus"; do
        for file in "$cache/raw/$catalog/"*.parquet; do
            [[ -s $file ]] || continue
            dest=$NANOCHAT_BASE_DIR/raw/$catalog/${file##*/}
            [[ -s $dest ]] || ln "$file" "$dest"
        done
    done
done
tokenizer=$w2/inputs/marin/nanochat/tokenizer
ln -sT "$tokenizer" "$NANOCHAT_BASE_DIR/tokenizer" 2>/dev/null || test "$(readlink "$NANOCHAT_BASE_DIR/tokenizer")" = "$tokenizer"
rank_receipt=$W17_SELECTION_DIR/rank-source.sha256
if [[ ! -s $W17_SELECTION_DIR/data-config.json || ! -s $rank_receipt ]] || ! sha256sum -c "$rank_receipt"; then
    "$python" "$runner/arith_selection.py" "$runner/protected.json" "$W17_SELECTION_DIR" "$workers"
    sha256sum "$runner/arith_selection.py" "$runner/protected.json" > "$rank_receipt.tmp"
    mv -T "$rank_receipt.tmp" "$rank_receipt"
fi
"$python" "$runner/build.py" "$W17_SELECTION_DIR" "$workers"
"$python" "$runner/audit.py" "$NANOCHAT_BASE_DIR" data/val "$W17_SELECTION_DIR/audit.json" "$workers"
cd "$root"
sha256sum runner/{arith_selection.py,audit.py,build.py,protected.json} selection/{data-config.json,selection.json,audit.json} \
    corpus/data/{fineweb_arith,finemath_arith,finemath_arith_half}/{manifest.json,train/*.parquet,val/*.parquet} > outputs.sha256
touch build.done
