#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
py=${S3_PYTHON:-python}
"$py" -m unittest discover tests -v
"$py" scripts/analyze.py development
sha256sum --quiet -c manifests/freeze.sha256
"$py" scripts/analyze.py validation
sha256sum --quiet -c manifests/pilot_freeze.sha256
"$py" scripts/compensation.py
"$py" scripts/diagnostics.py
"$py" scripts/sensitivity.py
"$py" scripts/figure.py
