#!/usr/bin/env bash
# Runs every experiment, most important first. Finished pieces are skipped, so it can be restarted at any time.
PY=${PY:-python}; cd "$(dirname "$0")"; mkdir -p logs; L="random1 random3 unident_s"
while pgrep -f "transplant.py -n 5 --parts 0 1 --procs 6$" >/dev/null; do sleep 2; done      # continue after a run that is still going
$PY specialist.py >> logs/spec_R_repair.log 2>&1                                                # specialists and generalists
for l in $L; do [ -f results/specialist/matrix-$l-R.npz ] || $PY specmatrix.py $l R 40; done    # everyone with everyone
$PY adaptive.py --layouts $L -n 4 --parts 6 > /dev/null                                         # built to adapt
$PY transplant.py -n 5 --parts 0 1 --procs 6 > logs/transplant_R2.log 2>&1                      # memory transplant, official partners
echo STAGE2 DONE
$PY distill.py --seeds 1 > logs/distill_1.log 2>&1                                              # trained to adapt
echo STAGE3 DONE
$PY switching.py --layouts $L -n 20 --parts 4                                                   # the team's role-switching partners
$PY transplant.py -n 5 --parts 0 1 --procs 6 --pools H --methods fcp mep hsp traj cole > logs/transplant_H.log 2>&1    # clones of people
echo STAGE4 DONE
$PY transplant.py -n 3 --parts 0 1 --procs 6 --pools T --methods fcp > logs/transplant_T.log 2>&1                      # FCP with its own training partners
$PY probe.py > logs/probe.log 2>&1
echo STAGE5 DONE
$PY people.py > logs/people.log 2>&1                                                              # is it worth knowing which person it is?
echo STAGE6 DONE
$PY distill.py --seeds 2 > logs/distill_2.log 2>&1                                              # a second run of the trained agents
echo PIPELINE DONE
