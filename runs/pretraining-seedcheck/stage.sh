#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

cd "$experiment"
exec 9>submit.lock
flock -n 9
test ! -e train-job-id
test -z "$(squeue --me --name=cs433-seedcheck -h -o %i)"
existing=$(sacct --starttime=2026-12-07 -X -n -P --name=cs433-seedcheck -o JobID)
if [[ -n $existing ]]; then
    echo "Existing seed-check job requires reconciliation" >&2
    exit 1
fi
test ! -e "$scratch/100-0-0/base_checkpoints"
test ! -e "$scratch/60-40-0/base_checkpoints"
for historical in "$mixture" "$factorial"; do
    (cd "$historical/runner" && sha256sum --quiet -c results.sha256)
done
sha256sum "$mixture/runner/results.sha256" "$factorial/runner/results.sha256" > historical-evidence.sha256
cp -- "$factorial/runner/"{data.json,fineweb_bpb.py,60-40-0.json} ./
cp -- "$factorial/runner/analyze.py" historical_analysis.py
cp -- "$factorial/runner/comparison.json" historical-comparison.json
cp -- "$repo/configs/mixtures/baseline.json" 100-0-0.json
sed 's/if k != "mixture"/if k not in {"mixture", "init_seed"}/g' "$factorial/runner/verify.py" > verify.py
mkdir -p manifests "$scratch"/{logs,100-0-0,60-40-0}
ln -sTfn "$mixture/runner/control" control
ln -sTfn "$factorial/runner/60-40-0" historical-60-40-0
for arm in 100-0-0 60-40-0; do ln -sTfn "$scratch/$arm" "$arm"; done
(cd "$repo" && "$python" "$experiment/verify.py" inputs "$mixture/corpus" "$experiment")
cmp fingerprints.json "$mixture/runner/fingerprints.json"
cmp fingerprints.json "$factorial/runner/fingerprints.json"
sha256sum "$repo/scripts/base_train.py" "$repo/scripts/chat_sft.py" > training-source.sha256
"$python" -c 'import initialize; from pathlib import Path; compile(initialize.instrument(Path(initialize.sys.argv[1]).read_text(encoding="utf-8")), "<seedcheck>", "exec")' "$repo/scripts/base_train.py"
for script in ./*.sh; do bash -n "$script"; done

mkdir -p "$index"
for item in runner logs 100-0-0 60-40-0; do ln -sTfn "$scratch/$item" "$index/$item"; done
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:4 -c 32 -t 01:45:00
      --array=0-1 --job-name=cs433-seedcheck --output="$scratch/logs/slurm-%A_%a.log"
      --wrap="bash $experiment/run.sh")
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee train-job-id
