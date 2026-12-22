#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$py" "$p/scripts/audit.py" >"$p/logs/audit.log" 2>&1
"$py" "$p/scripts/check_load.py" >"$p/logs/check_load.log" 2>&1
"$py" "$p/scripts/extract_behavior.py" >"$p/logs/extract.log" 2>&1
"$py" "$p/scripts/match_partners.py" | tee "$p/logs/e6.log"
if "$py" "$p/scripts/gate.py"; then
  "$py" "$p/scripts/contrasts.py" e6
  "$py" "$p/scripts/generate_figures.py" e6
fi
