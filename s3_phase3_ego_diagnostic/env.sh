cd "$(dirname "${BASH_SOURCE[0]}")/.."
source s3_phase2_existing_partners/env.sh
p=s3_phase3_ego_diagnostic
export PYTHONPATH="$PWD/$p/scripts:$PYTHONPATH" MPLBACKEND=Agg
