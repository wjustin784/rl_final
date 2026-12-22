#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
run_stage() { "$py" "$B/scripts/$1.py" "${@:2}"; }
stage_passed() { grep -q '"pass": true' "$B/results/$1/gate.json"; }
run_stage audit
sha256sum -c "$B/manifests/design.sha256"
run_stage select_base_partner
"$py" "$B/tests/test_capability_wrapper.py"
run_stage roll calibration
run_stage calibrate
sha256sum -c "$B/manifests/selected.sha256"
run_stage roll validation
run_stage validate_partners
run_stage probe
stage_passed validation || exit 0
run_stage roll pilot
"$py" -c "from calibrate import process; process('pilot')"
run_stage extract_handoffs calibration validation pilot
run_stage recovery
run_stage analyze calibration validation pilot
run_stage choices
run_stage rate_contrasts
run_stage figures
run_stage replay
if stage_passed pilot; then
 run_stage roll confirmatory
 "$py" -c "from calibrate import process; process('confirmatory')"
 run_stage extract_handoffs confirmatory
 run_stage analyze confirmatory
else
 echo 'Gate 2 inconclusive. No confirmation.'
fi
