#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
sha256sum --quiet -c "$root/source.sha256"
sha256sum --quiet -c "$root/inputs.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv
[[ -s $root/decode.json ]] || "$python" "$runner/probe.py" decode "$root/decode.json"
[[ -s $root/decode-fp32.json ]] || NANOCHAT_DTYPE=float32 "$python" "$runner/probe.py" decode "$root/decode-fp32.json"
"$python" "$runner/probe.py" speed "$root/speed.json"
