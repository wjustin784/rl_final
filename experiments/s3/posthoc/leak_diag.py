"""Why do inserted STAYs of slow_soup end up labelled O by the look-ahead label (0.3)?
For each inserted STAY with an O label on a step judged D: what made the script change its mind?"""
import sys; sys.path.insert(0, ".")
import collections, numpy as np
from s3.partners import make
from s3.rollout import Safe, build, play
from s3 import metrics as M
from s3.steplog import EV
for name, fast in (("slow_soup_s2", "O"),):
    for lay in ("random1", "random3", "unident_s"):
        why, ins_tot, leak, lab_steps = collections.Counter(), 0, 0, 0
        extra = collections.Counter()
        for pos in (0, 1):
            inner = make(name, 42); pr = Safe(inner); pair = [build("normal_partner"), pr]
            for log, _ in play(lay, pair if pos == 0 else pair[::-1], 900 + pos, 12):
                i, j = 1 - pos, pos
                side = M.side_labels(log, i)
                judged = np.array([x[i] for x in log.judged])
                ins = ~log.acted[:, i]
                ins_tot += ins.sum(); lab_steps += (side == fast).sum()
                bad = ins & (side == fast); leak += bad.sum()
                for t in np.nonzero(bad)[0]:
                    # first later step (with empty hand) where the judged side flips to the fast side
                    u = t
                    while u < log.T and judged[u] != fast: u += 1
                    if u >= log.T: why["never flips"] += 1; continue
                    took = (log.ev[t:u, j] == EV["SOUP_PICKUP"]).any()
                    put3 = (log.ev[t:u, j] == EV["PLACEMENT_IN_POT"]).any()
                    full = (log.pot[u, :, 0] == 3).any()     # a cooking or ready soup still exists when the script gives up
                    mate = tuple(log.pos[u, j])
                    if fast == "O": why["teammate took the soup first" if took else ("soup still there, teammate stands in the way" if full else "other")] += 1
                    else: why["teammate filled the pot first" if put3 else "other"] += 1
        print(f"{name} {lay}: inserted {ins_tot}, on the other side {leak/ins_tot:.1%}; those are {leak/lab_steps:.1%} of all {fast}-side steps; {dict(why)}")
