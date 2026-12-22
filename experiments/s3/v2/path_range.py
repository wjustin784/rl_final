"""Post-hoc, report only: how far apart are the path values (L/M) of people, S3 version 2 and R? Also speed by side.

  python -W ignore -m s3.v2.path_range

Same units as judgement A: one person's 400-step segment, one partner-game. Writes nothing.
"""
import numpy as np, pandas as pd
from s3.h3a import LAYOUTS, subtask_table, unit_table
from s3.v2 import validate as V
from s3.v2.pool import PARTS, names

own, nine = list(dict.fromkeys(names())), names(); d = pd.read_csv("results/s3a_v2_likeness_v1.csv"); seg, game = V.human_table()
v2 = V.agent_table(d[d.partner.isin(own)], own[-1]); r = V.agent_table(d[d.partner.str.startswith("bias") | (d.partner == V.PLAIN)], V.PLAIN); r = r[r.partner != V.PLAIN]
groups = {"humans": seg, "S3": V.pick(v2, nine), "R": r}; Q = [.05, .1, .25, .5, .75, .9, .95]
for c in ("path", "speed"):
    print(f"\n=== {c}, 400-step units: mean, sd, percentiles, and where the values lie against the humans' 5th-95th percentile")
    for l in LAYOUTS:
        h = seg[seg.layout == l][c].dropna(); lo, hi = h.quantile([.05, .95])
        for k, t in groups.items():
            x = t[t.layout == l][c].dropna(); print(f"   {l:10s} {k:7s} n={len(x):4d} mean {x.mean():.3f} sd {x.std():.3f} | " + " ".join(f"{v:.2f}" for v in x.quantile(Q)) + f" | below {(x < lo).mean():.0%}, inside {((x >= lo) & (x <= hi)).mean():.0%}, above {(x > hi).mean():.0%}; share of humans under this mean {(h < x.mean()).mean():.0%}")
print("\n=== path by third (geometric mean, humans = thirds of player-games; S3 = slow, middle, fast partners)"); geo = lambda x: np.exp(np.log(x.dropna()).mean())
for l in LAYOUTS: print(f"   {l:10s} humans " + " ".join(f"{geo(seg[(seg.layout == l) & (seg.third == k)].path):.3f}" for k in range(3)) + " | S3 " + " ".join(f"{geo(V.pick(v2[v2.layout == l], nine[slice(*PARTS[p])]).path):.3f}" for p in PARTS))
print("\n=== share of 400-step units with path under 0.8 / under 0.7")
for l in LAYOUTS: print(f"   {l:10s} " + " | ".join(f"{k} {(t[t.layout == l].path < .8).mean():.0%} / {(t[t.layout == l].path < .7).mean():.0%}" for k, t in groups.items()))
print("\n=== speed of the slow third of humans by side (multiple of the fast third; even subtasks, player-games)")
u = unit_table(subtask_table()); T = V.thirds_of(u)
for x in "OD": print(f"   side {x}: " + " | ".join(f"{l} " + " ".join(f"{np.exp(T[l][k]['log_m_' + x].mean() - T[l][2]['log_m_' + x].mean()):.2f}" for k in range(3)) for l in LAYOUTS))
for l in LAYOUTS:
    w = u[u.layout == l]; a, b = w.log_m_O - w.log_m_O.mean(), w.log_m_D - w.log_m_D.mean(); ok = a.notna() & b.notna()
    print(f"   {l:10s} correlation between a person's speed on the two sides: {np.corrcoef(a[ok], b[ok])[0, 1]:.2f} (n = {ok.sum()})")
