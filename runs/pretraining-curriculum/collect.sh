#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

prior=/scratch/bche/cs433-pretraining-factorial-a5c7c4a/runner
cooldown=/scratch/bche/cs433-pretraining-cooldown-a5c7c4a/runner
(cd "$prior" && sha256sum --quiet -c results.sha256)
(cd "$cooldown" && sha256sum --quiet -c results.sha256)
cmp "$prior/fingerprints.json" "$experiment/fingerprints.json"
for arm in front late; do
    result=$experiment/$arm
    test -e "$result/base.training-complete"
    test -e "$result/sft.training-complete"
    sha256sum -c "$result/checkpoints.sha256"
    for rank in {0..3}; do
        shard="$scratch/$arm/base_checkpoints/d12/optim_002457_rank$rank.pt"
        test -s "$shard"
        grep -Fq -- "  $shard" "$result/checkpoints.sha256"
        test -s "$result/exposure-rank$rank.json"
    done
    "$python" "$experiment/verify.py" result "$arm" "$experiment" "$scratch/$arm/base_checkpoints/d12" base
    "$python" "$experiment/verify.py" result "$arm" "$experiment" "$scratch/$arm/chatsft_checkpoints/d12" sft
done

cd "$experiment"
job=$(cat train-job-id)
sacct -j "$job" -X -P -o JobID,JobName,State,ExitCode,Start,End,Elapsed,NodeList,ReqTRES,AllocTRES > job-receipts.psv
for task in 0 1; do
    grep -E "^${job}_${task}\|[^|]+\|COMPLETED\|0:0\|" job-receipts.psv
    grep -F 'Loaded optimizer state from pretrained checkpoint' "logs/slurm-${job}_${task}.log"
done
"$python" analyze.py "$experiment"
sha256sum -- *.json *.py *.sh *.md *.psv manifests/*.json \
    {front,late,mixed,best}/{base,sft}.{evaluation.json,predictions.jsonl,ledger.json,metadata.json} \
    {front,late}/{exposure-rank*.json,checkpoints.sha256} {front,late,mixed}/fineweb-bpb.json \
    best/base.bpb-0.25.json logs/slurm-*.log > results.sha256
sha256sum --quiet -c results.sha256
{ awk '{print $2}' results.sha256; printf '%s\n' results.sha256 train-job-id; } | \
    tar -chzf "$scratch/compact-evidence.tar.gz" -T -
gzip -t "$scratch/compact-evidence.tar.gz"

work_index=$work/pretraining-curriculum-a5c7c4a
if [[ -d $work_index ]]; then
    for name in RESULTS.md comparison.json job-receipts.psv results.sha256; do
        ln -sTfn "$experiment/$name" "$work_index/$name" || true
    done
    ln -sTfn "$scratch/compact-evidence.tar.gz" "$work_index/compact-evidence.tar.gz" || true
fi
