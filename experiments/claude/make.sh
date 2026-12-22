#!/usr/bin/env bash
# From finished experiments to tables, figures, the document and the paper numbers (about 2 minutes). Slides: python ../../slides_claude/build.py (needs python-pptx).
PY=${PY:-python}; cd "$(dirname "$0")"; set -e
$PY analyze.py transplant specR adaptiveR partnersR distillR mergedR people scores quarters value late change switching rateR; [ -d results/probe ] && $PY analyze.py probe
$PY stale.py cause; $PY tracks.py 3; $PY tracks.py robust; [ -f results/mid/unident_s.npz ] && $PY tracks.py replicate
$PY figures.py; $PY report.py; $PY paper_numbers.py > /dev/null; echo MADE
