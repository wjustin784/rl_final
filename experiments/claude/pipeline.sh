#!/usr/bin/env bash
# Runs every experiment, most important first (about 3 hours on 6 cores). Finished pieces are skipped, so it can be restarted at any time.
PY=${PY:-python}; cd "$(dirname "$0")"; mkdir -p logs; L="random1 random3 unident_s"
[ -d results/humans ] || $PY humans.py > logs/humans.log 2>&1                                            # clones of individual people
$PY transplant.py -n 5 --parts 0 1 > logs/transplant_R.log 2>&1                                          # memory transplant, official partners
$PY specialist.py > logs/specialist.log 2>&1                                                              # specialists and PPO generalists
for l in $L; do [ -f results/specialist/matrix-$l-R.npz ] || $PY specmatrix.py $l R 40; done              # everyone with everyone
$PY adaptive.py --layouts $L -n 4 --parts 6 > logs/adaptive.log 2>&1                                      # recognise, then switch
$PY distill.py --seeds 1 --pools R > logs/distill_1.log 2>&1                                              # merged network (w0) and trained to adapt (w400)
$PY distill.py --seeds 2 3 --windows 0 --pools R > logs/distill_23.log 2>&1                               # merged network, runs 2 and 3
$PY switching.py --layouts $L --groups Reactive --what released > logs/switching_released.log 2>&1        # role-switching partners, memory kept and erased
$PY switching.py --layouts $L --groups Reactive --what built -n 40 --parts 2 > logs/switching_built.log 2>&1   # what is knowing these partners worth?
$PY change.py --methods hsp > logs/change.log 2>&1                                                        # the partner changes once: what does the old memory cost?
$PY transplant.py -n 5 --parts 0 1 --methods hsp --out results/late > logs/late.log 2>&1                  # delayed memory: is it the partner or the moment?
$PY people.py > logs/people.log 2>&1                                                                      # is it worth knowing which person it is?
for s in "specialists 6" merge matrix; do $PY longer.py $s; done > logs/longer.log 2>&1                   # are the specialists strong enough?
for s in "specialists 6" merge matrix; do $PY mid.py $s; done > logs/mid.log 2>&1                         # finding 4 with 30 new partners
$PY probe.py > logs/probe.log 2>&1                                                                        # can the partner be read from the memory?
echo PIPELINE DONE
