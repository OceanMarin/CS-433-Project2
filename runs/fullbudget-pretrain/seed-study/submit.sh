#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"

exec 9>"$root/submit.lock"
flock -n 9
test ! -e "$root/job-id"
mkdir -p "$root/logs"
sha256sum -c "$control/trainer.sha256"
"$python" "$control/runner/adapt_seed.py" scripts/chat_sft.py "$root/seeded_sft.py"
cmp "$root/seeded_sft.py" "$control/seeded_sft.py"
sha256sum scripts/chat_sft.py "$control/runner/adapt_seed.py" "$root/seeded_sft.py" > "$root/trainer.sha256"
args=(-A cs-433 --qos=academic -p l40s --gres=gpu:1 -N1 -n1 -c8 --mem=40G
      -t 00:40:00 --time-min=00:22:00 --array=0-4 --job-name=w2b-sl192-bpb
      --output="$root/logs/%A_%a.log" --wrap="bash $runner/run.sh")
sbatch --test-only "${args[@]}"
job=$(sbatch --parsable "${args[@]}")
printf '%s\n' "${job%%;*}" | tee "$root/job-id"
