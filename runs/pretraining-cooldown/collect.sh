#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

training=$(cat "$experiment/train-job-id")
evaluation=$training
jobs=$training
if [[ -s $experiment/evaluation-job-id ]]; then
    evaluation=$(cat "$experiment/evaluation-job-id")
    jobs=$training,$evaluation
fi
sacct -j "$jobs" -X -P -o JobID,JobName,State,ExitCode,Start,End,Elapsed,NodeList,AllocTRES \
    > "$experiment/job-receipts.psv"
for task in 0 1; do
    arm=fineweb
    control_log=$work/allocation-refine-a5c7c4a/slurm-5184157_147.log
    if [[ $task == 1 ]]; then
        arm=20-40-40
        control_log=$historical/logs/slurm-5221211_1.log
    fi
    job=${training}_${task}
    awk -F'|' -v job="${evaluation}_${task}" '$1 == job && $3 == "COMPLETED" && $4 == "0:0" && index($9, "gres/gpu:nvidia_l40s=4") {found=1} END {exit !found}' \
        "$experiment/job-receipts.psv"
    test -e "$experiment/$arm/base.training-complete"
    test -e "$experiment/$arm/sft.training-complete"
    log=$scratch/logs/slurm-$job.log
    grep -Em 4 '^Step 00(000|250|500|750) [|] Validation bpb:' "$log" > "$experiment/$arm/pre-cooldown-bpb-0.25.txt"
    grep -Em 4 '^Step 00(000|250|500|750) [|] Validation bpb:' "$control_log" > "$experiment/$arm/pre-cooldown-bpb-0.65.txt"
    evidence=$experiment/$arm/optimizer-evidence.txt
    grep -F 'Loaded optimizer state from pretrained checkpoint (momentum buffers only, LRs reset)' "$log" > "$evidence"
    for entry in 'max_seq_len=1024' 'embedding_lr=0.3' 'unembedding_lr=0.008' 'matrix_lr=0.02'; do
        grep -Fx "Inherited $entry from pretrained checkpoint" "$log" >> "$evidence"
    done
    sha256sum -c "$experiment/$arm/checkpoints.sha256"
done

"$python" "$experiment/summarize.py" "$experiment" "$historical/runner"
cd "$experiment"
sha256sum -- *.py *.sh *.json *.psv *.md control-fineweb-sft.sha256 \
    {fineweb,20-40-40}/{*.json,*.predictions.jsonl,checkpoints.sha256,optimizer-evidence.txt,pre-cooldown-bpb-*.txt} \
    > results.sha256
sha256sum -c results.sha256
