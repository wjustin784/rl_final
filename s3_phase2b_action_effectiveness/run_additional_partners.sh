#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
if ! "$py" -c 'from shared import *; exit(0 if json.loads((M/"gate1.json").read_text())["pass"] else 1)';then
  echo "Gate 1 closed. No new episodes."
  exit 0
fi
if [[ ${ANALYSIS_ONLY:-0} != 1 ]]; then
  run_jax_bc audit
  "$py" "$p/scripts/audit_additional_partners.py"
  "$py" "$p/scripts/evaluate_additional_partners.py"
  run_jax_bc evaluate
fi
"$py" "$p/scripts/extract_new.py" R_SP J_BC collect
"$py" "$p/scripts/clocks.py" BC SP
"$py" "$p/scripts/support.py" all
"$py" "$p/scripts/analyze_incremental_coverage.py"
"$py" "$p/scripts/sampling.py"
"$py" "$p/scripts/generate_figures.py"
