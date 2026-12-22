#!/bin/bash
set -eu
p=s3_phase2_existing_partners
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg
export PYTHONPATH=$PWD/$p/external/jax-aht
"$p/external/venv/bin/python" -u "$p/scripts/native_j.py"
