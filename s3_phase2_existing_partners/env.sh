p=s3_phase2_existing_partners
export PYTHONPATH="$PWD/$p/external/fast:$PWD:$PWD/experiments/external/s3_deps:$PWD/experiments/external/ZSC-Eval"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/phase2_mpl
py=${S3_PYTHON:-$HOME/miniconda3/envs/rl_assignment_3/bin/python}
