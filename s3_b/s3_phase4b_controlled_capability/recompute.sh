#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${S3_PYTHON:-python}
"$py" scripts/calibrate.py
"$py" scripts/validate_partners.py
"$py" -c "from calibrate import process; process('pilot')"
"$py" scripts/recovery.py
"$py" scripts/analyze.py calibration validation pilot
"$py" scripts/choices.py
"$py" scripts/rate_contrasts.py
"$py" scripts/figures.py
