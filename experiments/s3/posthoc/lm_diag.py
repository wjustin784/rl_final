"""Why does L/M of the scripted partner go up when it is slowed? Count effective steps spent wandering:
effective moves made while a soup is cooking and the partner holds a dish (nothing useful to do but wait)."""
import sys; sys.path.insert(0, ".")
import numpy as np
from s3.partners import SlowPartner, make
from s3.rollout import Safe, build, play
from s3 import metrics as M
from s3.steplog import DISH
for lay in ("random1", "random3", "unident_s"):
    for name in ("normal", "slow_onion_s2", "slow_both_s2"):
        tot = dict(L=0, M=0, wait=0); n = 0
        for pos in (0, 1):
            inner = SlowPartner(1.0, 1.0, 3) if name == "normal" else make(name, 3)
            pair = [build("normal_partner"), Safe(inner)]
            for log, _ in play(lay, pair if pos == 0 else pair[::-1], 70 + pos, 15):
                i = 1 - pos; lab = M.label_steps(log, i)
                cooking = ((log.pot[:-1, :, 0] == 3) & (log.pot[:-1, :, 1] < 20)).any(1)
                ready = ((log.pot[:-1, :, 0] == 3) & (log.pot[:-1, :, 1] >= 20)).any(1)
                w = (log.held[:-1, i] == DISH) & cooking & ~ready & (lab["cls"] == M.EFF)
                for r in M.subtasks(log, i, lab):
                    if r["std"]:
                        tot["L"] += r["L"]; tot["M"] += r["M"]; tot["wait"] += int(w[r["t0"]:r["t1"]+1].sum()); n += 1
        print(f"{lay:10s} {name:14s} L/M {tot['L']/tot['M']:.3f}; effective steps while holding a dish and waiting for a cooking soup: {tot['wait']/tot['M']:.1%} of M; L/M without them {tot['L']/(tot['M']-tot['wait']):.3f}")
