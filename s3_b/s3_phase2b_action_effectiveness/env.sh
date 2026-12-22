cd "$(dirname "${BASH_SOURCE[0]}")/.."
source s3_phase2_existing_partners/env.sh
p=s3_phase2b_action_effectiveness
export PYTHONPATH="$PWD/$p/scripts:$PYTHONPATH" MPLBACKEND=Agg
q=s3_phase2_existing_partners
run_jax_bc() {
  env PYTHONPATH="$PWD/$q/external/jax-aht:$PWD/$q/scripts" JAX_PLATFORMS=cpu "$q/external/venv/bin/python" -u "$p/scripts/new_j.py" "$@"
}
