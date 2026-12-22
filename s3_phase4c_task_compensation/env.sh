cd "$(dirname "${BASH_SOURCE[0]}")/.."
source s3_phase2_existing_partners/env.sh
C=s3_phase4c_task_compensation
export PYTHONPATH="$PWD/$C/scripts:$PYTHONPATH"
