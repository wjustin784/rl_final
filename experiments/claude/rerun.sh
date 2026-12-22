#!/bin/bash
# All re-runs after the TA meeting, one after the other. Start: setsid nohup nice -n 10 ./rerun.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")"; mkdir -p logs; exec 9> logs/rerun.lock; flock -n 9 || exit 1
export PYTHONDONTWRITEBYTECODE=1; PY=/home/chi/miniconda3/envs/zsceval/bin/python; now() { date '+%m-%d %H:%M'; }
run() { n=$1; shift; echo "$(now) start $n" >> logs/rerun.log; "$@" > logs/rerun_$n.log 2>&1; e=$?; echo "$(now) end   $n (exit $e, failed $(grep -c FAILED logs/rerun_$n.log))" >> logs/rerun.log; }
for s in train_R eval_R s2; do run $s $PY rerun.py $s; done
run gru $PY distill.py --seeds 2 3 --windows 400 --pools R
run view $PY rerun.py view
run late $PY transplant.py -n 5 --parts 0 1 --methods fcp mep traj cole --out results/late
run change $PY change.py --methods fcp mep traj cole
for s in cross warm train_M eval_M; do run $s $PY rerun.py $s; done
run probe timeout 7200 $PY probe.py
for s in train_R eval_R s2 view cross warm train_M eval_M; do run again_$s $PY rerun.py $s; done      # finished pieces are skipped, only failures run again
echo "$(now) ALL DONE" >> logs/rerun.log
