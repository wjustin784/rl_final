#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$py" "$p/scripts/gate.py"
sha256sum --check --quiet "$p/manifests/design.sha256"
"$py" "$p/scripts/analyze_utility.py" >"$p/logs/e8.log" 2>&1
"$py" "$p/scripts/generate_figures.py" e8
"$py" "$p/scripts/verify_outputs.py" >"$p/logs/checks.log" 2>&1
