"""Post-hoc, report only: the path term L/M as a raw level, humans next to the scripted partners.

Speed can only be compared as a ratio (humans are recorded at another rate), but L/M is steps over steps, so its
level can be compared directly. Every wasted step is also put into a class. For an effective step t inside a standard
subtask, waste(t) = 1 - (distance to the next useful interaction before t, minus the distance after t):
0 = progress, 1 = no progress, 2 = one step back. Summed over a subtask this is exactly M - L.

  wait   the item in hand cannot be used now: a dish and no soup is ready, or an onion and every pot is full
  jam    within 3 steps after a move that the teammate blocked, or the teammate stands within one cell
  other  the rest
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3 import metrics as M
from s3.h3a import LAYOUTS, subtask_table, unit_table
from s3.partners import SlowPartner, make
from s3.replay import load_games
from s3.rollout import Safe, build, play
from s3.steplog import DISH, ONION
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
CLASSES = ("wait", "jam", "other")


def waste(log, i):
    """One row per standard subtask: L, M, and the wasted steps of each class."""
    lay, lab, j = M.get_layout(log.layout), M.label_steps(log, i), 1 - i
    full, ready = log.pot[:-1, :, 0] == 3, (log.pot[:-1, :, 0] == 3) & (log.pot[:-1, :, 1] >= M.COOK_TIME)
    h = log.held[:-1, i]
    wait = ((h == DISH) & ~ready.any(1)) | ((h == ONION) & full.all(1))
    near = np.abs(log.pos[:-1, i] - log.pos[:-1, j]).sum(1) <= 1
    jam = near | np.convolve(lab["blocked"], [0, 1, 1, 1])[:log.T].astype(bool)
    rows = []
    for r in M.subtasks(log, i, lab):
        if not (r["std"] and r["kept"]):
            continue
        out, hits = dict.fromkeys(CLASSES, 0), [t for t in range(r["t0"], r["t1"] + 1) if log.ev[t, i]]
        node = lambda t: (tuple(int(v) for v in log.pos[t, i]), int(log.ori[t, i]))
        a = r["t0"]
        for b in hits:                       # one leg: from the last interaction to this one
            goal = node(b)
            for t in range(a, b):
                if lab["cls"][t] == M.EFF:
                    w = 1 - (lay.dist(node(t), goal) - lay.dist(node(t + 1), goal))
                    out["wait" if wait[t] else "jam" if jam[t] else "other"] += w
            a = b + 1
        assert sum(out.values()) == r["M"] - r["L"], (out, r)
        rows.append(dict(side=r["side"], num=r["num"], t0=r["t0"], L=r["L"], M=r["M"], **out))
    return rows


if __name__ == "__main__":
    rows = []
    for meta, log in load_games():
        for i in (0, 1):
            rows += [dict(layout=meta["layout"], trial=meta["trial"], pid=meta["pid"][i], **r) for r in waste(log, i)]
    h = pd.DataFrame(rows)
    u = unit_table(subtask_table())
    ev = h[h.num % 2 == 0].groupby(["layout", "trial", "pid"])[["L", "M", *CLASSES]].sum().reset_index()
    u = u.merge(ev, on=["layout", "trial", "pid"])
    tab = []
    for lay in LAYOUTS:
        x = u[u.layout == lay].sort_values("group_LT", kind="stable"); k = len(x) // 3
        for name, g in (("human strong", x.tail(k)), ("human weak", x.head(k))):
            tab.append(dict(layout=lay, who=name, path=np.exp(g.log_LM.mean()), **{c: (g[c] / g.M).mean() for c in CLASSES}))
        for name in ("normal", "slow_both_s1", "slow_both_s2", "slow_both_s3", "slow_onion_s2"):
            acc = []
            for pos in (0, 1):
                inner = SlowPartner(1.0, 1.0, 3) if name == "normal" else make(name, 3)
                pair = [build("normal_partner"), Safe(inner)]
                for log, _ in play(lay, pair if pos == 0 else pair[::-1], 170 + pos, 60):
                    acc += waste(log, 1 - pos)
            g = pd.DataFrame(acc)
            tab.append(dict(layout=lay, who=name, path=g.L.sum() / g.M.sum(), **{c: g[c].sum() / g.M.sum() for c in CLASSES}))
    t = pd.DataFrame(tab)
    print("[path = shortest / walked; the three classes are wasted steps as a share of the steps walked]")
    print(t.round(3).to_string(index=False))
    p = t.pivot(index="who", columns="layout", values="path"); p["average"] = np.exp(np.log(p).mean(1))
    print("\n[path level]"); print(p.round(2).to_string())
    c = t.groupby("who")[list(CLASSES)].mean(); print("\n[wasted steps by class, average over maps]"); print(c.round(3).to_string())

    # the same levels with the 4.4 method: log per unit, mean per group, average over maps; pair bootstrap for humans
    from s3.h3a import pair_weights
    from s3.stats import ci
    from s3.validate import agent_units
    u = u.reset_index(drop=True); w = np.vstack([np.ones((1, len(u))), pair_weights(u, sorted(u.pair.unique()), 4000, np.random.default_rng(5))])
    lev = {}
    for li, lay in enumerate(LAYOUTS):
        idx = np.nonzero((u.layout == lay).values)[0]; idx = idx[np.argsort(u.group_LT.values[idx], kind="stable")]
        x, ww = u.log_LM.values[idx], w[:, idx].astype(float); k = np.floor(ww.sum(1) / 3)[:, None]
        before = np.cumsum(ww, 1) - ww; after = ww.sum(1)[:, None] - before - ww
        for name, g in (("human weak", np.clip(k - before, 0, ww)), ("human strong", np.clip(k - after, 0, ww))):
            lev.setdefault(name, np.empty((len(w), 3)))[:, li] = (g * x).sum(1) / g.sum(1)
    a = agent_units(pd.read_csv("results/s3a_h3c_v1.csv")); a = a[a.ego == "normal_partner"].groupby(["partner", "layout"]).log_LM.mean().unstack()
    print("\n[path level, 4.4 method; scripts from the H3c games]")
    for name, v in lev.items():
        avg = v.mean(1); lo, hi = ci(avg[1:]); per = [f"{np.exp(v[0, i]):.2f} [{np.exp(ci(v[1:, i])[0]):.2f}, {np.exp(ci(v[1:, i])[1]):.2f}]" for i in range(3)]
        print(f"{name:15s} average {np.exp(avg[0]):.3f} [{np.exp(lo):.3f}, {np.exp(hi):.3f}]   per map {per}")
    for p in ("normal_partner", "slow_both_s1", "slow_both_s2", "slow_both_s3", "slow_onion_s1", "slow_onion_s2", "slow_onion_s3"):
        x = a.loc[p, list(LAYOUTS)].values; below = {n: float((v[1:].mean(1) > x.mean()).mean()) for n, v in lev.items()}
        print(f"{p:15s} average {np.exp(x.mean()):.3f}   per map {np.exp(x).round(2).tolist()}   below weak humans in {below['human weak']:.1%} of resamples")
