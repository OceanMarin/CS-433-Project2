#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup.sh"
fresh=$(cat "$w50/fresh.job-id")
late=$(cat "$w50/soup-late.job-id")
early4=$(cat "$root/s123-early.job-id")
late4=$(cat "$root/s123-late.job-id")
w2job=$(cat "$root/w2.job-id")
"$python" -u "$runner/study.py" watch "$root" "$fresh" "$late" "$early4" "$late4" "$w2job"
