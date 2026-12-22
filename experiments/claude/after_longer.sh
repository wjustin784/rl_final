#!/usr/bin/env bash
# when the longer specialists are done: let the paused jobs go on, merge the longer specialists, compare
cd "$(dirname "$0")"
while pgrep -f "longer.py specialists" > /dev/null; do sleep 1; done
pkill -CONT -f "mid.py specialists 3"; echo "LONGER specialists finished $(date +%H:%M:%S)"
$PY longer.py merge > logs/longer_merge.log 2>&1; $PY longer.py matrix > logs/longer_matrix.log 2>&1; echo "LONGER finished $(date +%H:%M:%S)"
