#!/usr/bin/env bash
set -euo pipefail

prior=/scratch/bche/cs433-pretraining-factorial-a5c7c4a
scratch=/scratch/bche/cs433-pretraining-curriculum-a5c7c4a
runner=$scratch/runner
work_index=/work/cs-433/team_test/bche/pretraining-curriculum-a5c7c4a
cd "$runner"

(cd "$prior/runner" && sha256sum --quiet -c results.sha256)
cp -- "$prior/runner/"{data.json,verify.py} "$runner/"
cp -- /scratch/bche/cs433-pretraining-mixture-a5c7c4a/runner/summarize.py "$runner/pairing.py"
cp -- "$prior/runner/60-40-0.json" front.json
cp -- front.json late.json
sed "s|^scratch=$prior\$|scratch=$scratch|" "$prior/runner/setup.sh" > setup.sh
sed -e 's/60-40-0/front/g' -e 's/60-0-40/late/g' \
    -e 's/"${launch\[@\]}" -m scripts.base_train --/CURRICULUM_ARM="$arm" CURRICULUM_AUDIT_DIR="$results" "${launch[@]}" "$experiment\/curriculum_train.py"/' \
    "$prior/runner/run.sh" > run.sh
grep -Fq 'CURRICULUM_ARM="$arm"' run.sh
bash -n setup.sh
bash -n run.sh

mkdir -p "$scratch"/{logs,front,late} "$runner/manifests"
ln -sTfn "$prior/corpus" "$scratch/corpus"
ln -sTfn "$prior/runner/control" "$runner/control"
ln -sTfn "$prior/60-40-0" "$runner/mixed"
ln -sTfn /scratch/bche/cs433-pretraining-cooldown-a5c7c4a/runner/20-40-40 "$runner/best"
for item in front late logs; do ln -sTfn "$scratch/$item" "$runner/$item"; done

source "$runner/setup.sh"
"$python" "$runner/verify.py" inputs "$scratch/corpus" "$runner"
cmp "$prior/runner/fingerprints.json" "$runner/fingerprints.json"
if mkdir -p "$work_index"; then
    for item in runner logs front late; do ln -sTfn "$scratch/$item" "$work_index/$item" || true; done
fi
