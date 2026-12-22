#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
"$py" "$p/scripts/audit_existing.py"
"$py" "$p/scripts/analyze_post_invalid.py" H R J
"$py" "$p/scripts/post_tables.py"
"$py" "$p/scripts/test_post.py" | tee "$p/logs/tests"
"$py" "$p/scripts/clocks.py" H R J
"$py" "$p/scripts/analyze_joint_coverage.py"
"$py" "$p/scripts/support.py"
"$py" "$p/scripts/generate_figures.py"
