#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
py=${PYTHON:-python}
sha256sum -c configs/lock.sha256
"$py" scripts/pilot.py |tee logs/run
"$py" scripts/detail.py |tee logs/detail
"$py" scripts/common.py |tee logs/common
"$py" scripts/check.py
