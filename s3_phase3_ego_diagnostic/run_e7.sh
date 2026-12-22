#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$py" "$p/scripts/gate.py"
sha256sum --check --quiet "$p/manifests/design.sha256"
"$py" -u "$p/scripts/evaluate_ego.py" >"$p/logs/native_check.log" 2>&1
"$py" "$p/scripts/diagnostic.py" >"$p/logs/diagnostic.log" 2>&1
"$py" "$p/scripts/contrasts.py" e7
"$py" "$p/scripts/generate_figures.py" e7
