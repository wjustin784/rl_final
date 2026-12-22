#!/usr/bin/env bash
# From finished experiments to tables, figures, report, page, paper numbers and slides (about 2 minutes).
PY=${PY:-python}; cd "$(dirname "$0")"; set -e
$PY analyze.py transplant specR adaptiveR partnersR distillR mergedR people scores quarters value late change
$PY stale.py cause; $PY tracks.py 3; $PY tracks.py robust; $PY figures.py; $PY report.py; $PY paper_numbers.py > /dev/null
echo "slides: python ../../slides_claude/build.py (needs python-pptx)"
