#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/external/ZSC-Eval:$PWD" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/external/.mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=results/analysis/s3b_20261215
mkdir -p "$d"
external/venv/bin/python -u "$@" 2>&1 | tee -a "$d/run.log"
