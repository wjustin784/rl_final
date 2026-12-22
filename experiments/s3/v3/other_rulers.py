"""Does the verdict of judgement A depend on how the distance is measured? Post-hoc, report only (2026-12-22). Games of the formal likeness run, nothing new is played.

  python -W ignore -m s3.v3.other_rulers [1 2 3 4 5 6]    # without numbers: all parts, about a minute; the parts do not depend on each other

1. Four ways to compare two groups of values, each against its own people-against-people limit (95th percentile of random halves, as A1).
2. The three metrics together: energy distance between groups of (speed, path, efficiency), each divided by the spread of people on that map. Against all people, and against the pairs that were not copied (as A2).
3. Which people are missing: a distance does not say whether the slowest or the least direct people are left out.
4. Whole games (three stretches of 400 steps) as the unit, on both sides.
5. The distance as a multiple of the typical (median) distance between two halves of people, the form used by Simmons et al. (arXiv 2610.31726).
6. Waiting counted as slow: speed = effective steps / all steps.
"""
import sys
import numpy as np, pandas as pd
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table
from s3.v2.pool import names as v2_names
from s3.v2.validate import pick, ruler, show
from s3.v3.partners import NAMES
from s3.v3.validate import METRICS, SEED_A1, games, people, raw

B, PAIR_SPLITS, SEED = 500, 1000, 20261222


def cdfs(x, y):
    p = np.sort(np.concatenate([x, y])); f = lambda v: np.searchsorted(np.sort(v), p[:-1], side="right") / len(v); return f(x) - f(y), np.diff(p)


WAYS = {"mean difference": lambda x, y: abs(x.mean() - y.mean()),
        "Wasserstein (used)": lambda x, y: (lambda g, s: (abs(g) * s).sum())(*cdfs(x, y)),
        "energy": lambda x, y: (lambda g, s: (g ** 2 * s).sum())(*cdfs(x, y)),
        "largest gap (KS)": lambda x, y: abs(cdfs(x, y)[0]).max()}


def halves(units, rng):
    u = np.unique(units); return np.isin(units, rng.choice(u, len(u) // 2, replace=False))


def one_by_one(h, pool, rng):
    rows = []
    for c in METRICS:
        for l in LAYOUTS:
            x = h[h.layout == l].dropna(subset=[c]); v, u = x[c].to_numpy(), x.unit.to_numpy(); y = pool[pool.layout == l][c].dropna().to_numpy(); d = {k: ([], []) for k in WAYS}
            for _ in range(B):
                a = halves(u, rng); s = y[rng.integers(0, len(y), a.sum())]
                for k, f in WAYS.items(): d[k][0].append(f(v[a], v[~a])); d[k][1].append(f(v[a], s))
            rows += [dict(way=k, metric=c, layout=l, ratio=np.median(q) / np.percentile(p, 95)) for k, (p, q) in d.items()]
    return pd.DataFrame(rows)


def energy(x, y):
    far = lambda a, b: np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).mean(); return 2 * far(x, y) - far(x, x) - far(y, y)


def together(h, pool, rng, cols=METRICS, heldout=False, of=95):
    """Ratio per map; `of`: percentile of the distances between people that counts as 1. Held out: partners that copy ten pairs, as many games as those pairs have segments, against the other nine pairs."""
    out = []
    for l in LAYOUTS:
        x, y = (t[t.layout == l].dropna(subset=list(cols)) for t in (h, pool)); s = x[list(cols)].std().to_numpy(); xv, yv = x[list(cols)].to_numpy() / s, y[list(cols)].to_numpy() / s; p, q = [], []
        if heldout:
            xp, yp = np.array([str(k) for k in x.pair]), np.array([str(k) for k in y.pair]); w = 1 / y.groupby("person").speed.transform("size").to_numpy(); names = np.unique([str(k) for k in h.pair])
        for _ in range(PAIR_SPLITS if heldout else B):
            if heldout: ten = rng.choice(names, 10, replace=False); a, b = np.isin(xp, ten), np.isin(yp, ten) * w; k = rng.choice(len(yv), a.sum(), p=b / b.sum())
            else: a = halves(x.unit.to_numpy(), rng); k = rng.integers(0, len(yv), a.sum())
            p.append(energy(xv[a], xv[~a])); q.append(energy(xv[~a] if heldout else xv[a], yv[k]))
        out.append(np.median(q) / np.percentile(p, of))
    return out


def ends(h, pools, rng):
    """Share of each pool beyond the slowest / fastest tenth of people (10% = as many as people), and people outside the middle 90% of the pool."""
    rows = []
    for c in METRICS:
        for l in LAYOUTS:
            x = h[h.layout == l].dropna(subset=[c]); v, u = x[c].to_numpy(), x.unit.to_numpy(); low, high = np.percentile(v, [10, 90])
            for k, p in pools.items():
                y = p[p.layout == l][c].dropna().to_numpy(); a, b = np.percentile(y, [5, 95]); rows.append(dict(metric=c, layout=l, pool=k, low=(y < low).mean(), high=(y > high).mean(), people_below=(v < a).mean(), people_above=(v > b).mean()))
            z = []
            for _ in range(B):
                a = halves(u, rng); lo, hi = np.percentile(v[a], [10, 90]); m, n = np.percentile(v[a], [5, 95]); z.append([(v[~a] < lo).mean(), (v[~a] > hi).mean(), (v[~a] < m).mean(), (v[~a] > n).mean()])
            z = np.array(z); rows.append(dict(metric=c, layout=l, pool="other half of people", **dict(zip(("low", "high", "people_below", "people_above"), z.mean(0))))); rows.append(dict(metric=c, layout=l, pool="   5th percentile", **dict(zip(("low", "high", "people_below", "people_above"), np.percentile(z, 5, axis=0)))))
            rows.append(dict(metric=c, layout=l, pool="   95th percentile", **dict(zip(("low", "high", "people_below", "people_above"), np.percentile(z, 95, axis=0)))))
    return pd.DataFrame(rows)


def whole_games(d):
    """People: one row per player-game, all standard subtasks. Partners: three games of the same partner (S3-A: that copy the same person), added up."""
    g = subtask_table().groupby(["layout", "trial", "pid"]); h = raw(add_terms(g[COUNTS].sum()[g.size() >= MIN_SUB]).reset_index()).assign(unit=lambda x: x.trial)
    c = pd.DataFrame({k: d[f"par_std_{k}_O"] + d[f"par_std_{k}_D"] for k in COUNTS}).assign(layout=d.layout, partner=d.partner, copied=d.par_copied, n=d.par_std_n_O + d.par_std_n_D)
    key = ["layout", "partner", "copied"]; c["three"] = c.groupby(key).cumcount() // 3; g = c.groupby([*key, "three"]); t = g[[*COUNTS, "n"]].sum()[g.size() == 3]
    return h, raw(add_terms(t.loc[t.n >= MIN_SUB, COUNTS]).reset_index()).assign(unit=lambda x: np.arange(len(x)))


if __name__ == "__main__":
    parts = set(sys.argv[1:]) or set("123456"); d = pd.read_csv("results/s3a_v3_likeness_v1.csv"); h, rng = people()[0], np.random.default_rng(SEED); f = lambda v: " ".join(f"{q:.2f}" for q in v)
    pools = {"S3-A v3": games(d[d.partner.isin(NAMES)]), "S3-A v2": pick(games(d[d.partner.str.startswith("near")]), v2_names()), "R": games(d[d.partner.str.startswith("bias")])}
    if "1" in parts:
        print("people, 400-step segments with a value per map: " + " ".join(str(int(h[h.layout == l].speed.notna().sum())) for l in LAYOUTS))
        for k, p in pools.items():
            r = one_by_one(h, p, rng); print(f"\n1. {k}: distance / limit, one metric at a time (<= 1: no further from people than people from people)")
            print(r.pivot(index="way", columns=["metric", "layout"], values="ratio").loc[list(WAYS)].reindex(columns=pd.MultiIndex.from_product([METRICS, LAYOUTS])).round(2).assign(passes=r[r.ratio <= 1].groupby("way").size().reindex(list(WAYS)).fillna(0).astype(int)).to_string())
    if "2" in parts:
        print("\n2. three metrics together, energy distance / limit, " + " ".join(LAYOUTS))
        for k, p in pools.items(): print(f"   {k:8s} all people {f(together(h, p, rng))} | speed and path only {f(together(h, p, rng, ('speed', 'path')))}")
        print(f"   S3-A v3  against pairs that were not copied {f(together(h, pools['S3-A v3'], rng, heldout=True))}")
    if "3" in parts:
        e = ends(h, pools, rng); print("\n3. share of the pool beyond the lowest / highest tenth of people; share of people below / above the middle 90% of the pool. Average of the maps (single maps)")
        for c in METRICS:
            for k in e.pool.unique():
                x = e[(e.metric == c) & (e.pool == k)]; print(f"   {c:10s} {k:22s}" + "   ".join(f"{n} {x[n].mean():.0%} ({' '.join(f'{q:.0%}' for q in x[n])})" for n in ("low", "high", "people_below", "people_above")))
    if "4" in parts:
        big, three = whole_games(d[d.partner.isin(NAMES)]); print(f"\n4. whole games as the unit: {len(big)} player-games, {len(three)} sets of three partner games")
        for title, p in (("S3-A v3, both sides about 1,200 steps", three), ("R, both sides about 1,200 steps", whole_games(d[d.partner.str.startswith("bias")])[1])): r = ruler(big, p, METRICS, SEED_A1); show(f"   {title}: {r.ok.sum()}/9", r)
    if "5" in parts:
        print("\n5. three metrics together: distance as a multiple of the median distance between two halves of people, " + " ".join(LAYOUTS))
        for k, p in pools.items(): print(f"   {k:8s} {f(together(h, p, rng, of=50))}")
    if "6" in parts:
        w = lambda t: t.assign(speed=t.efficiency / t.path); print("\n6. waiting counted as slow (speed = effective / all steps)")      # efficiency / path = (L/T) / (L/M) = M/T
        for k, p in pools.items(): r = ruler(w(h), w(p).assign(unit=np.arange(len(p))), ("speed",), SEED_A1); print(f"   {k:8s} distance / limit {f(r.ratio)}   raw means people " + " ".join(f"{w(h)[h.layout == l].speed.mean():.2f}" for l in LAYOUTS) + " | pool " + " ".join(f"{w(p)[p.layout == l].speed.mean():.2f}" for l in LAYOUTS))
