"""Post-hoc, report only: does "R lacks the slow humans" depend on what the normal partner is matched to?

Speed is only comparable as a multiple of a reference (S3_METRICS.md 0.6). s2_ruler.py matches the normal partner to the
strong third of humans. Here it is matched to other groups instead; everything else is the same as in s2_ruler.py.
"""
import sys, io, contextlib; sys.path.insert(0, "."); sys.path.insert(0, "s3/posthoc")
with contextlib.redirect_stdout(io.StringIO()):
    import s2_ruler as Z
import numpy as np, pandas as pd
from human_likeness import dist_to_human, noise_ceiling
from s3.h3a import LAYOUTS
from s3.validate import agent_units

REFS = {"fastest tenth by m": lambda x: x.sort_values("m").tail(max(1, len(x) // 10)),
        "strong third (used)": lambda x: x.sort_values("group_LT", kind="stable").tail(len(x) // 3),
        "strong half": lambda x: x.sort_values("group_LT", kind="stable").tail(len(x) // 2),
        "middle third": lambda x: x.sort_values("group_LT", kind="stable").iloc[len(x) // 3: len(x) - len(x) // 3],
        "all humans": lambda x: x}
games = Z.whole.rename("m").reset_index().merge(Z.u[["layout", "trial", "pid", "group_LT"]], on=["layout", "trial", "pid"])
own = lambda d: np.exp(d.groupby(["layout", "partner"]).log_m.mean())
R = own(agent_units(pd.read_csv("results/s3a_h3b_v1.csv")))
slowest = {l: (R[l] / R[l]["normal_partner"]).drop("normal_partner").dropna().sort_values() for l in LAYOUTS}
pools = {"R": Z.pools["R (20 partners)"], "S3 slow": Z.pools["S3 slow (6 partners)"], "2/3 R + 1/3 S3": Z.pools["2/3 R + 1/3 S3 slow"]}

for name, pick in REFS.items():
    ref = {l: np.exp(np.log(pick(games[games.layout == l]).m).mean()) for l in LAYOUTS}
    g = games.assign(speed=games.m / games.layout.map(ref)); h = Z.h.assign(speed=Z.h.m / Z.h.layout.map(ref))
    weak = {l: np.exp(np.log(g[g.layout == l].sort_values("group_LT", kind="stable").head((g.layout == l).sum() // 3).speed).mean()) for l in LAYOUTS}
    print(f"\n=== normal partner matched to: {name}")
    print("   weak third mean speed        " + "  ".join(f"{l} {weak[l]:.2f}" for l in LAYOUTS))
    print("   humans slower than slowest R " + "  ".join(f"{l} {(g[g.layout == l].speed < slowest[l].iloc[0]).mean():.0%}" for l in LAYOUTS)
          + "   (second slowest: " + "  ".join(f"{(g[g.layout == l].speed < slowest[l].iloc[1]).mean():.0%}" for l in LAYOUTS) + ")")
    for title, hh in (("weak third", h[h.weak]), ("all humans", h)):
        rng = np.random.default_rng(0); c = noise_ceiling(hh, "speed", rng)
        for pool, p in pools.items():
            r = [dist_to_human(hh[hh.layout == l], p[p.layout == l], "speed", c[l][2], rng) / c[l][1] for l in LAYOUTS]
            print(f"   vs {title:10s} {pool:15s}" + "  ".join(f"{x:5.2f}" for x in r) + f"   passes {sum(x <= 1 for x in r)}/3")
