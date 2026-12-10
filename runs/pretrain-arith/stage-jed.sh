#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
transfer=$HOME/.cs433-transfer/$(basename "$root")
mkdir -p "$transfer"
exec 9>"$root/stage.lock"
flock -n 9
cd "$root"
test -e build.done
sha256sum -c outputs.sha256
tar -cf "$transfer/corpus.tar.partial" corpus/data selection/{data-config.json,selection.json,audit.json} \
    runner/{arith_selection.py,audit.py,build.py,protected.json} outputs.sha256
mv -T "$transfer/corpus.tar.partial" "$transfer/corpus.tar"
cd "$transfer"
sha256sum corpus.tar > corpus.tar.sha256.tmp
mv -T corpus.tar.sha256.tmp corpus.tar.sha256
