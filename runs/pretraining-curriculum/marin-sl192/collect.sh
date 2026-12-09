#!/usr/bin/env bash
set -euo pipefail

root=/scratch/bche/cs433-marin-integration-9796ab9
source "$root/setup.sh"
front=$root/curriculum-front
job=$(cat "$front/job-id")
out=$front/verified
mkdir -p "$out/tokenizer"
sacct -j "$job" -X -P -o JobID,State,ExitCode,Elapsed,NodeList,AllocTRES > "$out/job-receipt.psv"
awk -F'|' -v job="$job" '$1==job && $2=="COMPLETED" && $3=="0:0" && index($6,"gres/gpu:nvidia_l40s=1") {ok=1} END {exit !ok}' "$out/job-receipt.psv"
base=$front/nanochat/base_checkpoints/curriculum-front
(cd "$base" && sha256sum -c SHA256SUMS)
cp "$base/SHA256SUMS" "$out/base.SHA256SUMS"
for file in tokenizer.pkl token_bytes.pt; do
    cmp "$base/tokenizer/$file" "$front/nanochat/tokenizer/$file"
    cp "$base/tokenizer/$file" "$out/tokenizer/$file"
done
cp "$front/runner.sh" "$out/runner.sh"
cp "$front/slurm-$job.log" "$out/slurm.log"
"$venv/bin/python" analyze.py "$front/nanochat/results/curriculum-front_outputs.jsonl" > "$out/analysis.txt"
"$venv/bin/python" "$front/verify.py" "$root" "$out" "$job"
checkpoint=$(cat "$out/checkpoint-path")
sha256sum "$checkpoint" > "$out/model.sha256"
(cd "$out" && sha256sum -- *.json *.jsonl *.md *.txt *.log *.psv *.sh *.SHA256SUMS model.sha256 checkpoint-path tokenizer/* > SHA256SUMS)
(cd "$out" && sha256sum -c SHA256SUMS)
tar -czf "$front/evidence.tar.gz" -C "$out" .
sha256sum "$front/evidence.tar.gz"
