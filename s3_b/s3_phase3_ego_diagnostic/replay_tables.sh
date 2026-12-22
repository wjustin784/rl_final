#!/bin/bash
# Recompute tables from the packaged records without importing upstream agents.
set -euo pipefail
cd "$(dirname "$0")/.."
p=s3_phase3_ego_diagnostic
py=${S3_PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
"$py" "$p/scripts/match_partners.py"
"$py" "$p/scripts/gate.py" || { status=$?; if [ "$status" = 3 ]; then exit 0; else exit "$status"; fi; }
"$py" "$p/scripts/contrasts.py" e6
"$py" "$p/scripts/contrasts.py" e7
"$py" "$p/scripts/analyze_utility.py" --from-csv
"$py" "$p/scripts/verify_outputs.py"
"$py" "$p/scripts/generate_figures.py"
