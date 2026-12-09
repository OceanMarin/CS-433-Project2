#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
if [[ ! -s $root/variants.json ]]; then
    transfer=$HOME/.cs433-transfer/$(basename "$root")
    (cd "$transfer" && sha256sum -c corpus.tar.sha256)
    tar -xf "$transfer/corpus.tar" -C "$root"
    (cd "$root" && sha256sum -c outputs.sha256)
    NANOCHAT_BASE_DIR=$corpus "$python" "$runner/verify.py" variants "$root" > "$root/variants.json.tmp"
    sha256sum "$root/outputs.sha256" "$root/variants.json.tmp" | sed 's@variants.json.tmp@variants.json@' > "$root/variants.sha256"
    mv "$root/variants.json.tmp" "$root/variants.json"
fi
