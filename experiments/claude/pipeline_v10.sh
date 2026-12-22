#!/usr/bin/env bash
# Runs every experiment, most important first. Finished pieces are skipped, so it can be restarted at any time.
PY=${PY:-python}; cd "$(dirname "$0")"; mkdir -p logs; L="random1 random3 unident_s"; GRU="fcp mep hsp traj cole"
[ -n "$WAIT" ] && while pgrep -f "results/late$" >/dev/null; do sleep 1; done
$PY transplant.py -n 5 --parts 0 1 > logs/transplant_R.log 2>&1                                          # memory transplant, official partners
$PY specialist.py >> logs/spec_R_repair.log 2>&1                                                          # specialists and PPO generalists
for l in $L; do [ -f results/specialist/matrix-$l-R.npz ] || $PY specmatrix.py $l R 40; done              # everyone with everyone
$PY adaptive.py --layouts $L -n 4 --parts 6 > logs/adaptive.log 2>&1                                      # recognise, then switch
$PY distill.py --seeds 1 --pools R > logs/distill_1b.log 2>&1                                             # merged network (w0) and trained to adapt (w400)
$PY switching.py --layouts $L --groups Reactive --what released > logs/switching_released.log 2>&1        # role-switching partners, memory kept and erased
$PY change.py --methods hsp > logs/change.log 2>&1                                                        # the partner changes once: what does the old memory cost?
$PY transplant.py -n 5 --parts 0 1 --methods hsp --out results/late > logs/late.log 2>&1                  # delayed memory: is it the partner or the moment?
echo STAGE4 DONE
$PY switching.py --layouts $L --groups Reactive --what built -n 40 --parts 2 > logs/switching_built.log 2>&1   # what is knowing the partner worth when it keeps switching roles?
echo STAGE5 DONE
$PY distill.py --seeds 2 3 --windows 0 --pools R > logs/distill_23.log 2>&1                               # merged network, runs 2 and 3
echo STAGE6 DONE
$PY people.py > logs/people.log 2>&1                                                                      # is it worth knowing which person it is?
echo STAGE7 DONE
$PY transplant.py -n 3 --parts 0 1 --pools H --methods $GRU > logs/transplant_H.log 2>&1                  # memory transplant with clones of people
$PY probe.py > logs/probe.log 2>&1                                                                        # can the partner be read from the memory?
echo PIPELINE DONE
