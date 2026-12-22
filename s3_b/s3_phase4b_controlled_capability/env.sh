cd "$(dirname "${BASH_SOURCE[0]}")/.."
source s3_phase2_existing_partners/env.sh
B=s3_phase4b_controlled_capability
export PYTHONPATH="$PWD/$B/scripts:$PYTHONPATH" MPLBACKEND=Agg
