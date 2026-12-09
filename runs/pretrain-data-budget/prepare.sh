#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
w17=/scratch/bche/cs433-pretrain-arith-ctx_6ffe884d9c5e
w18=/scratch/bche/cs433-pretrain-code-select-ctx_407bd4bf4c9a
repo=$w2/inputs/marin/repo
python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
export NANOCHAT_BASE_DIR=$root/corpus PYTHONPATH=$runner:$repo:$w18/runner HF_HOME=$root/cache/hf
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
transfer=$HOME/.cs433-transfer/$(basename "$root")
mkdir -p "$root/selection" "$NANOCHAT_BASE_DIR" "$transfer"
sources=(finemath_w24_quality finemath_w24_fresh codeparrot_w24_fresh)
case "${1:-}" in
    stage)
        for name in "${sources[@]}"; do test -s "$root/selection/$name.json"; done
        sources=()
        ;;
    finemath_w24_quality|finemath_w24_fresh|codeparrot_w24_fresh) sources=("$1");;
    *) exit 2;;
esac
test "$(cat "$w2/inputs/marin/team-commit")" = 9796ab994331a7eabc27792091aedb5c76e2dd2d
cd "$w2"
sha256sum -c "$root/audit-inputs.sha256"
cd "$repo"
for catalog in HuggingFaceTB--finemath/finemath-4plus/train codeparrot--codeparrot-clean/default/train; do
    mkdir -p "$NANOCHAT_BASE_DIR/raw/$catalog"
    for source in "$w2/corpus" "$w17/corpus"; do
        for file in "$source/raw/$catalog/"*.parquet; do
            [[ -s $file ]] || continue
            link=$NANOCHAT_BASE_DIR/raw/$catalog/${file##*/}
            [[ -s $link ]] || ln -s "$file" "$link"
        done
    done
done
ln -sT "$w2/corpus/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer" 2>/dev/null || \
    test "$(readlink "$NANOCHAT_BASE_DIR/tokenizer")" = "$w2/corpus/tokenizer"
w18_web=$HOME/.cs433-transfer/$(basename "$w18")/fineweb-val
(cd "$w18_web" && sha256sum -c files.sha256)
for name in "${sources[@]}"; do
    receipt=$root/selection/$name.json
    if [[ ! -s $receipt ]]; then
        work=$(mktemp -d "/tmp/w24-${SLURM_JOB_ID:-manual}.XXXXXXXX")
        trap 'rm -rf -- "$work"' EXIT
        ln -s "$NANOCHAT_BASE_DIR/raw" "$work/raw"
        ln -s "$NANOCHAT_BASE_DIR/tokenizer" "$work/tokenizer"
        mkdir -p "$root/corpus/data"
        NANOCHAT_BASE_DIR=$work "$python" "$runner/build.py" "$root" "$w2/corpus/data" "$w18/references" "$w18_web" \
            "$name" "${SLURM_CPUS_PER_TASK:-20}" > /dev/null
    fi
done
[[ $1 == stage ]] || exit 0
cd "$root"
corpora=(corpus/data/{finemath_w24_quality,finemath_w24_fresh,codeparrot_w24_fresh})
find "${corpora[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
receipts=(selection/{finemath_w24_quality,finemath_w24_fresh,codeparrot_w24_fresh}.json)
sha256sum "${receipts[@]}" >> outputs.sha256
tar -cf "$transfer/corpus.tar.partial" "${corpora[@]}" "${receipts[@]}" outputs.sha256
mv -T "$transfer/corpus.tar.partial" "$transfer/corpus.tar"
cd "$transfer"
sha256sum corpus.tar > corpus.tar.sha256.tmp
mv -T corpus.tar.sha256.tmp corpus.tar.sha256
