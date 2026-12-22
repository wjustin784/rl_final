"""Post-hoc, report only: when an R partner stands still (other idle), is there anything on its side to do?"""
import sys, collections; sys.path.insert(0, ".")
import numpy as np
from pools import ego_spec, reference_pool
from s3 import metrics as M
from s3.rl_rollout import play_net
for lay, name in (("unident_s", "bias7_final"), ("unident_s", "bias2_final"), ("random3", "bias7_final"), ("random1", "bias1_mid")):
    c, n = collections.Counter(), 0
    for pos in (0, 1):
        for log, _ in play_net(lay, ego_spec(lay, "fcp", 1), reference_pool(lay)[name], pos, 8, 99):
            i = 1 - pos; lab = M.label_steps(log, i)
            for t in np.nonzero(lab["cls"] == M.W_STAY)[0]:
                ready = any(int(p[0]) == 3 and int(p[1]) >= 20 for p in np.atleast_2d(log.pot[t]))
                c[({0: "empty", 1: "onion", 2: "dish", 3: "soup"}.get(int(log.held[t, i])), "soup ready" if ready else "no soup ready")] += 1; n += 1
    print(lay, name, n, "idle steps:", {k: round(v / n, 2) for k, v in c.most_common()})
