#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
bash "$p/run_existing_analysis.sh"
if "$py" -c 'from shared import *; exit(0 if json.loads((M/"gate1.json").read_text())["pass"] else 1)'; then
  bash "$p/run_additional_partners.sh"
else
  echo "Gate 1 closed. Retain existing pool."
fi
"$py" "$p/scripts/check_outputs.py"
