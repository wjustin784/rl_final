"""Why S3-A copies the gap between slow and fast people and not their raw speed (post-hoc, report only, writes nothing)

  python -W ignore -m s3.v2.raw_speed

1. How long are the stops? A stop of one or two steps (0.15-0.3 s) is the time between two key presses.
2. Which p would the nine partners need to have the raw speeds of people, and how do people compare with S3-A and R then?
"""
import collections
import numpy as np, pandas as pd
from s3 import metrics as M
from s3.h3a import COUNTS, EXCLUDED, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table
from s3.replay import load_games
from s3.steplog import STAY
from s3.v2.pool import names

sub = subtask_table(); u = unit_table(sub); third = {}
for l in LAYOUTS:
    h = u[u.layout == l].sort_values("group_LT", kind="stable"); k = len(h) // 3
    for i, r in enumerate(h.itertuples()): third[(l, r.trial, r.pid)] = 0 if i < k else (2 if i >= len(h) - k else 1)
runs = {0: collections.Counter(), 1: collections.Counter(), 2: collections.Counter()}                                  # length of the stop -> idle steps in stops of that length
free = collections.Counter()
for meta, log in load_games():
    if (meta["lname"], meta["trial"]) in EXCLUDED: continue
    for i in (0, 1):
        g = third.get((meta["layout"], meta["trial"], meta["pid"][i]))
        if g is None: continue
        lab = M.label_steps(log, i); stay = log.act[:, i] == STAY; length = np.zeros(log.T, int); t = 0
        while t < log.T:
            if stay[t]:
                e = t
                while e < log.T and stay[e]: e += 1
                length[t:e] = e - t; t = e
            else: t += 1
        for q in M.subtasks(log, i, lab):
            if not (q["std"] and q["kept"]): continue
            s = slice(q["t0"], q["t1"] + 1); c = lab["cls"][s]
            free[g] += int(((c != M.W_POT) & (c != M.W_COLL)).sum())
            for n in length[s][c == M.W_STAY]: runs[g][int(n)] += 1
print("1. standing still, as a share of the steps without waiting (all kept standard subtasks, three maps pooled)")
for g, n in ((0, "weak humans"), (1, "middle"), (2, "strong humans")):
    tot = sum(runs[g].values()); b = [sum(v for k, v in runs[g].items() if lo <= k <= hi) for lo, hi in ((1, 2), (3, 4), (5, 10 ** 6))]
    print(f"   {n:14s} {tot / free[g]:.1%} = stops of 1-2 steps {b[0] / free[g]:.1%} + 3-4 steps {b[1] / free[g]:.1%} + 5 steps or more {b[2] / free[g]:.1%}; 3 or more {(b[1] + b[2]) / free[g]:.1%}   (share of the standing still: {b[0] / tot:.0%} / {b[1] / tot:.0%} / {b[2] / tot:.0%})")
key = ["layout", "trial", "pid"]; g = sub.groupby(key); m = add_terms(g[COUNTS].sum()).m[g.size() >= MIN_SUB]
q = np.mean([np.quantile(m.loc[l], (np.arange(9) + .5) / 9) for l in LAYOUTS], 0)
print("\n2. nine p that copy the raw speeds of people: " + " ".join(f"{x:.2f}" for x in q) + "   | used now: " + " ".join(f"{int(n[5:]) / 1000:.2f}" for n in names()))
print("   raw speed of people, all maps: lowest %.2f, median %.2f, highest %.2f; effective actions per second at 6.67 steps per second: median %.1f, highest %.1f" % (m.min(), m.median(), m.max(), 6.67 * m.median(), 6.67 * m.max()))
print("   people whose raw speed is above S3-A's slowest p (0.491): " + " ".join(f"{l} {(m.loc[l] > .491).mean():.0%}" for l in LAYOUTS))
print("   weak / strong of people with a tick twice as long (raw speed doubled, capped at 1) and as recorded: " + " | ".join(f"{l} " + " ".join(f"{np.exp(np.mean([np.log(min(f * m[(l, r.trial, r.pid)], 1)) for r in u[u.layout == l].itertuples() if third[(l, r.trial, r.pid)] == 0]) - np.mean([np.log(min(f * m[(l, r.trial, r.pid)], 1)) for r in u[u.layout == l].itertuples() if third[(l, r.trial, r.pid)] == 2])):.2f}" for f in (2, 1)) for l in LAYOUTS))
