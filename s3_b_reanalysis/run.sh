#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/experiments/external/s3_deps:$PWD/experiments/external/ZSC-Eval"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/s3breanalysis PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-$HOME/miniconda3/envs/rl_assignment_3/bin/python}
for stage in extract analysis diagnostics replay figures; do
    "$py" -u "s3_b_reanalysis/scripts/$stage.py"
done
