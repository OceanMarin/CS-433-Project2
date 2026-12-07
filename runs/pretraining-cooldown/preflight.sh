#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

# Both reported control stages must have successful four-L40S Slurm receipts.
sacct -j 5184157_147,5221211_1,5221211_2 -X -n -P -o JobID,State,ExitCode,AllocTRES > "$experiment/control-job-receipts.psv"
"$python" "$experiment/verify.py" preflight "$experiment" "$historical" "$archive"
(cd "$archive/base" && sha256sum -c SHA256SUMS)
sha256sum -c "$historical/20-40-40/checkpoints.sha256"
(cd "$archive/../.." && grep -F '  refinement/pre2457_sft147/' SHA256SUMS | sha256sum -c -)
archived_eval=$archive/../../../evaluations/refinement/pre2457_sft147
cmp "$archived_eval/evaluation.json" "$historical/control/sft.evaluation.json"
cmp "$archived_eval/predictions.jsonl" "$historical/control/sft.predictions.jsonl"
cmp "$archived_eval/checkpoint-metadata.json" "$historical/control/sft.metadata.json"
sha256sum "$archive/model_000147.pt" > "$experiment/control-fineweb-sft.sha256"
