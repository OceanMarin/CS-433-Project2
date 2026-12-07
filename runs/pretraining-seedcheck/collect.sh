#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
cd "$experiment"

sha256sum -c historical-evidence.sha256
for historical in "$mixture" "$factorial"; do
    (cd "$historical/runner" && sha256sum --quiet -c results.sha256)
done
sha256sum -c training-source.sha256
job=$(cat train-job-id)
log_dir=$scratch/logs
ln -sTfn "$log_dir" logs
format=JobID,JobName,State,ExitCode,Start,End,Elapsed,NodeList,ReqTRES,AllocTRES
sacct -j 5184157_147,5221211_2,5225114_0 -X -P -o "$format" > historical-job-receipts.psv
sacct -j "$job" -X -P -o "$format" > job-receipts.psv
for task in 5184157_147 5221211_2 5225114_0; do
    grep -E "^$task\|[^|]+\|COMPLETED\|0:0\|.*gres/gpu=4" historical-job-receipts.psv
done
for task in 0 1; do
    grep -E "^${job}_${task}\|[^|]+\|COMPLETED\|0:0\|.*gres/gpu=4" job-receipts.psv
    log=$log_dir/slurm-${job}_${task}.log
    [[ $(grep -c '^NVIDIA L40S,' "$log") == 4 ]]
    grep -F 'Loaded optimizer state from pretrained checkpoint' "$log"
done
for arm in 100-0-0 60-40-0; do
    test -e "$arm/base.training-complete"
    test -e "$arm/sft.training-complete"
    sha256sum -c "$arm/checkpoints.sha256"
    for rank in {0..3}; do
        grep -Fq "  $scratch/$arm/base_checkpoints/d12/optim_002457_rank$rank.pt" "$arm/checkpoints.sha256"
        grep -Fq "  $scratch/$arm/chatsft_checkpoints/d12/optim_000147_rank$rank.pt" "$arm/checkpoints.sha256"
    done
    "$python" verify.py result "$arm" "$experiment" "$scratch/$arm/base_checkpoints/d12" base
    "$python" verify.py result "$arm" "$experiment" "$scratch/$arm/chatsft_checkpoints/d12" sft
done
"$python" analyze.py "$experiment"
evidence=(*.json *.py *.sh *.md *.psv manifests/*.json train-job-id training-source.sha256 historical-evidence.sha256)
evidence+=({control,historical-60-40-0,100-0-0,60-40-0}/{*.json,*.predictions.jsonl})
evidence+=({100-0-0,60-40-0}/checkpoints.sha256 logs/slurm-"$job"_*.log)
sha256sum -- "${evidence[@]}" > results.sha256
sha256sum --quiet -c results.sha256
tar -chzf "$scratch/compact-evidence.tar.gz" "${evidence[@]}" results.sha256
gzip -t "$scratch/compact-evidence.tar.gz"

for item in RESULTS.md comparison.json job-receipts.psv results.sha256; do
    ln -sTfn "$experiment/$item" "$index/$item"
done
ln -sTfn "$scratch/compact-evidence.tar.gz" "$index/compact-evidence.tar.gz"
