#!/usr/bin/env bash
# Everything after the first specialists, most important first. Finished pieces are skipped, so it can be restarted at any time.
PY=${PY:-python}; cd "$(dirname "$0")"; mkdir -p logs; L="random1 random3 unident_s"
until grep -q "DONE\|SPEC_R_END" logs/spec_R.log || ! pgrep -f "specialist.py$" >/dev/null; do sleep 2; done
for l in $L; do [ -f results/specialist/matrix-$l-R.npz ] || $PY specmatrix.py $l R 40; done
$PY adaptive.py --layouts $L -n 4 --parts 6
echo STAGE1 DONE
$PY transplant.py -n 5 --parts 0 1 --procs 6 > logs/transplant_R.log 2>&1
echo STAGE2 DONE
$PY distill.py --seeds 1 > logs/distill_1.log 2>&1
echo STAGE3 DONE
$PY transplant.py -n 5 --parts 0 1 --procs 6 --pools H --methods fcp mep hsp traj cole > logs/transplant_H.log 2>&1
$PY switching.py --layouts $L -n 20 --parts 4
echo STAGE4 DONE
$PY specialist.py --pool H > logs/spec_H.log 2>&1
for l in $L; do $PY specmatrix.py $l H 40; done
PARTNER_POOL=H $PY adaptive.py --layouts $L -n 4 --parts 6
echo STAGE5 DONE
$PY probe.py > logs/probe.log 2>&1
$PY distill.py --seeds 2 3 > logs/distill_23.log 2>&1
$PY transplant.py -n 3 --parts 0 1 --procs 6 --pools T --methods fcp > logs/transplant_T.log 2>&1
$PY selfplay.py
echo PIPELINE DONE
