#!/bin/bash
# Longer training on both sides. Start: setsid nohup nice -n 10 ./budget.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")"; mkdir -p logs; exec 9> logs/budget.lock; flock -n 9 || exit 1
export PYTHONDONTWRITEBYTECODE=1; PY=/home/chi/miniconda3/envs/zsceval/bin/python; now() { date '+%m-%d %H:%M'; }
run() { n=$1; shift; echo "$(now) start $n" >> logs/budget.log; "$@" > logs/budget_$n.log 2>&1; e=$?; echo "$(now) end   $n (exit $e, failed $(grep -c FAILED logs/budget_$n.log))" >> logs/budget.log; }
for s in train eval train4 eval4 s2; do run $s $PY budget.py $s; done
for s in train eval train4 eval4 s2; do run again_$s $PY budget.py $s; done      # finished pieces are skipped, only failures run again
echo "$(now) ALL DONE" >> logs/budget.log
