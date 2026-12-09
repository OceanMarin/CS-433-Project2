#!/usr/bin/env bash
set -euo pipefail

prior=/scratch/bche/cs433-pretraining-mixture-a5c7c4a
scratch=/scratch/bche/cs433-pretraining-factorial-a5c7c4a
runner=$scratch/runner
work_index=/work/cs-433/team_test/bche/pretraining-factorial-a5c7c4a
cd "$runner"

(cd "$prior/runner" && sha256sum --quiet -c results.sha256)
cp -- "$prior/runner/"{data.json,verify.py,fineweb_bpb.py} "$runner/"
sed "s|^scratch=$prior\$|scratch=$scratch|" "$prior/runner/setup.sh" > setup.sh
sed -e 's/50-30-20/60-40-0/g' -e 's/20-40-40/60-0-40/g' \
    -e 's/"$base\/meta_002457.json"/"$base\/meta_002457.json" "$base"\/optim_002457_rank*.pt/' \
    "$prior/runner/run.sh" > run.sh
bash -n setup.sh
bash -n run.sh

mkdir -p "$scratch"/{logs,60-40-0,60-0-40} "$runner/manifests"
ln -sTfn "$prior/corpus" "$scratch/corpus"
ln -sTfn "$prior/control" "$runner/control"
ln -sTfn "$prior/20-40-40" "$runner/20-40-40"
for arm in 60-40-0 60-0-40; do ln -sTfn "$scratch/$arm" "$runner/$arm"; done
ln -sTfn "$scratch/logs" "$runner/logs"

source "$runner/setup.sh"
"$python" "$runner/verify.py" inputs "$scratch/corpus" "$runner"
cmp "$prior/runner/fingerprints.json" "$runner/fingerprints.json"

# The work index is optional when the course fileset is at its storage limit.
if mkdir -p "$work_index"; then
    for item in runner logs 60-40-0 60-0-40; do ln -sTfn "$scratch/$item" "$work_index/$item" || true; done
fi
