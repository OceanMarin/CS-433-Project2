#!/usr/bin/env bash
set -euo pipefail
umask 077
runner=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$runner")
w2=/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a
repo=$w2/inputs/marin/repo
python=/work/cs-433/team_test/bche/CS433-project-build-your-own-llm/.venv/bin/python
export NANOCHAT_BASE_DIR=$w2/corpus PYTHONPATH=$repo:$runner PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$root/audit"
(cd "$w2" && sha256sum -c "$root/audit-inputs.sha256")
transfer=$HOME/.cs433-transfer/$(basename "$root")
mkdir -p "$root/audit/data"
if [[ ! -e $root/audit/fineweb-verified ]]; then
    (cd "$transfer" && sha256sum -c fineweb.tar.sha256)
    tar -xf "$transfer/fineweb.tar" -C "$root/audit/data"
    (cd "$root/audit/data" && sha256sum -c "$transfer/fineweb.files.sha256")
    cmp "$root/audit/data/fineweb/manifest.json" "$w2/corpus/data/fineweb/manifest.json"
    touch "$root/audit/fineweb-verified"
fi
for name in finemath_fullbudget codeparrot_fullbudget; do
    target=$w2/corpus/data/$name
    link=$root/audit/data/$name
    ln -sT "$target" "$link" 2>/dev/null || test "$(readlink "$link")" = "$target"
done
g++ -O3 -std=c++17 "$runner/replay.cpp" -o "$root/audit/replay"
cd "$repo"
"$python" "$runner/capacity.py" "$root" "$root/audit/data" "${SLURM_CPUS_PER_TASK:-24}" > "$root/audit/w2.json.tmp"
mv "$root/audit/w2.json.tmp" "$root/audit/w2.json"
mkdir -p "$transfer"
cp "$root/audit/w2.json" "$transfer/w2.json.tmp"
mv "$transfer/w2.json.tmp" "$transfer/w2.json"
