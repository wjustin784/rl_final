#!/usr/bin/env bash
# second half of the queue: half-trained partners (mid.py) as soon as cores are free, never more than six processes, then the memory probe
PY=${PY:-python}; cd "$(dirname "$0")"
$PY mid.py specialists 2 > logs/mid_spec_a.log 2>&1 & A=$!
while [ "$(grep -c '\.pt' logs/people.log)" -lt 18 ]; do sleep 1; done; echo "PEOPLE specialists finished $(date +%H:%M:%S)"
$PY mid.py specialists 1 > logs/mid_spec_b.log 2>&1 & B=$!
while pgrep -f "python people.py$" > /dev/null; do sleep 1; done; echo "PEOPLE finished $(date +%H:%M:%S)"
$PY mid.py specialists 3 > logs/mid_spec_c.log 2>&1 & C=$!
wait $A $B $C; echo "MID SPECIALISTS finished $(date +%H:%M:%S)"
PROCS=3 $PY probe.py > logs/probe.log 2>&1 & D=$!
$PY mid.py merge > logs/mid_merge.log 2>&1; echo "MID MERGE finished $(date +%H:%M:%S)"
wait $D; echo "PROBE finished $(date +%H:%M:%S)"
$PY mid.py matrix > logs/mid_matrix.log 2>&1; echo "MID MATRIX finished $(date +%H:%M:%S)"
