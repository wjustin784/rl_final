#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
bash "$p/run_e6.sh"
"$py" "$p/scripts/gate.py" || { status=$?; if [ "$status" = 3 ]; then exit 0; else exit "$status"; fi; }
bash "$p/run_e7.sh"
bash "$p/run_e8.sh"
