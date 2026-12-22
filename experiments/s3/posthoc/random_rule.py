"""Post-hoc, report only: when does the script's "3 steps on one cell -> one random step" rule fire for the normal partner?"""
import sys; sys.path.insert(0, ".")
import collections
import numpy as np
from s3.h3a import LAYOUTS
from s3.partners import SlowPartner
from s3.rollout import Safe, build, play
HELD = {0: "empty hand", 1: "holds an onion", 2: "holds a dish", 3: "holds a soup"}
for lay in LAYOUTS:
    c, n, steps = collections.Counter(), 0, 0
    for pos in (0, 1):
        inner = SlowPartner(1.0, 1.0, 3); fired = []; plain = inner.inner.step
        def step(mdp, st, i):
            a = plain(mdp, st, i); fired.append(inner.inner.stuck_time >= 3); return a
        inner.inner.step = step
        pair = [build("normal_partner"), Safe(inner)]
        for log, _ in play(lay, pair if pos == 0 else pair[::-1], 270 + pos, 60):
            i, f = 1 - pos, np.array(fired); fired.clear(); assert len(f) == log.T
            cooking = ((log.pot[:-1, :, 0] == 3) & (log.pot[:-1, :, 1] < 20)).any(1)
            near = np.abs(log.pos[:-1, 0] - log.pos[:-1, 1]).sum(1) <= 1
            for t in np.nonzero(f)[0]:
                h = int(log.held[t, i])
                c["waiting for a soup (dish in hand, a pot is cooking)" if h == 2 and cooking[t] else "next to the teammate, " + HELD[h] if near[t] else "other, " + HELD[h]] += 1
            n += int(f.sum()); steps += log.T
    print(f"{lay}: fires on {n / steps:.1%} of all steps;", "; ".join(f"{k} {v / n:.0%}" for k, v in c.most_common(5)))
