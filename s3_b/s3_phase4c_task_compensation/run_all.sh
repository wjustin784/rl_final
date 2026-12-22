#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$py" "$C/scripts/inventory.py"
"$py" "$C/scripts/audit_4b.py"
"$py" -m unittest discover "$C/tests" -v
"$py" "$C/scripts/run.py" development
"$py" "$C/scripts/analyze.py" development
(cd "$C" && sha256sum --quiet -c manifests/freeze.sha256)
"$py" "$C/scripts/run.py" validation
"$py" "$C/scripts/analyze.py" validation
"$py" "$C/scripts/extract.py"
(cd "$C" && sha256sum --quiet -c manifests/pilot_freeze.sha256)
"$py" "$C/scripts/pilot.py"
"$py" "$C/scripts/replay.py" development validation source pilot
S3_PYTHON="$py" bash "$C/recompute.sh"
