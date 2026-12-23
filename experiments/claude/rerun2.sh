#!/bin/bash
# Five open questions after the re-runs (items 1, 2, 3, 5, 6). Start: setsid nohup nice -n 10 ./rerun2.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")"; mkdir -p logs; exec 9> logs/rerun2.lock; flock -n 9 || exit 1
export PYTHONDONTWRITEBYTECODE=1; PY=/home/chi/miniconda3/envs/zsceval/bin/python; now() { date '+%m-%d %H:%M'; }
run() { n=$1; shift; echo "$(now) start $n" >> logs/rerun2.log; "$@" > logs/rerun2_$n.log 2>&1; e=$?; echo "$(now) end   $n (exit $e, failed $(grep -c FAILED logs/rerun2_$n.log))" >> logs/rerun2.log; }
for s in self why warm2 train2 s2rm test2; do run $s $PY rerun2.py $s; done
for s in self why warm2 train2 s2rm test2; do run again_$s $PY rerun2.py $s; done      # finished pieces are skipped, only failures run again
echo "$(now) ALL DONE" >> logs/rerun2.log
