#!/usr/bin/env bash
# Everything after the first specialists, most important first. Finished pieces are skipped, so it can be restarted at any time.
PY=${PY:-python}; cd "$(dirname "$0")"; mkdir -p logs; L="random1 random3 unident_s"
until grep -q "DONE\|SPEC_R_END" logs/spec_R.log || ! pgrep -f "specialist.py$" >/dev/null; do sleep 2; done
$PY specialist.py > logs/spec_R_repair.log 2>&1 &     # repeats only runs that were unstable or are missing
REPAIR=$!
$PY adaptive.py --layouts random1 -n 4 --parts 6 --procs 2
wait $REPAIR
echo REPAIR DONE
for l in $L; do [ -f results/specialist/matrix-$l-R.npz ] || $PY specmatrix.py $l R 40; done
$PY adaptive.py --layouts random3 unident_s -n 4 --parts 6
echo STAGE1 DONE
$PY transplant.py -n 5 --parts 0 1 --procs 6 > logs/transplant_R.log 2>&1
echo STAGE2 DONE
$PY distill.py --seeds 1 > logs/distill_1.log 2>&1
echo STAGE3 DONE
$PY switching.py --layouts $L -n 20 --parts 4
$PY transplant.py -n 5 --parts 0 1 --procs 6 --pools H --methods fcp mep hsp traj cole > logs/transplant_H.log 2>&1
echo STAGE4 DONE
$PY transplant.py -n 3 --parts 0 1 --procs 6 --pools T --methods fcp > logs/transplant_T.log 2>&1
$PY probe.py > logs/probe.log 2>&1
echo STAGE5 DONE
$PY longgen.py > logs/longgen.log 2>&1 &
LONG=$!
$PY specialist.py --pool H --procs 3 > logs/spec_H.log 2>&1
wait $LONG
for l in $L; do $PY specmatrix.py $l H 40; done
PARTNER_POOL=H $PY adaptive.py --layouts $L -n 4 --parts 6
echo STAGE6 DONE
$PY distill.py --seeds 2 3 > logs/distill_23.log 2>&1
echo PIPELINE DONE
