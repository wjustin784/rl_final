#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/external/ZSC-Eval:$PWD" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/external/.mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=results/analysis/player_split_20261215
mkdir -p "$d"
if [[ $# -gt 0 ]]; then
    external/venv/bin/python -u "$@" 2>&1 | tee -a "$d/run.log"
else
    for stage in validate rank checks sensitivity audit; do
        external/venv/bin/python -u "player_split_${stage}.py" 2>&1 | tee -a "$d/run.log"
    done
fi
