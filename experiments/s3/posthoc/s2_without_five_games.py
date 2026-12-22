"""Post-hoc, report only: does S2's behaviour check still pass when the 5 idle games leave the human reference?
Reads S2's published files (git show origin/main:experiments/results/... saved to a folder given as argv[1])."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W
from human_likeness import seg_metrics
D = sys.argv[1] + "/"; B = 500; MET = ("SR", "SI", "dwell"); LAY = ("random1", "random3", "unident_s")
EX = {("random1", "h47"), ("random3", "h33"), ("random3", "h48"), ("random3", "h73"), ("unident_s", "h31")}
h = pd.read_csv(D + "s2_20261214_human_metrics.csv")
def agents(path, recover=None):
    d = pd.read_csv(path)
    if recover is not None:
        r = pd.read_csv(recover); d = pd.concat([d[~((d.layout == "random1") & (d.group == "Stochastic"))], r[(r.layout == "random1") & (r.group == "Stochastic")]])
    rows = []
    for x in d.itertuples():    # in these event logs 1 is always the partner, 0 the ego
        p = 1; ev = [(int(t), int(i), e) for t, i, e in json.loads(x.events)]
        m = seg_metrics(ev, [None] + [[[0, 1], [0, 1]]] * 400, 1, 401, p); rows.append(dict(layout=x.layout, group=x.group, **{k: m[k] for k in MET}))
    return pd.DataFrame(rows)
def half(d, rng): u = d.unit.unique(); a = set(rng.choice(u, len(u) // 2, replace=False)); return d.unit.isin(a).values
def ratios(hh, ag, rng, groups):
    out = {}
    for l in LAY:
        for m in MET:
            d = hh[hh.layout == l].dropna(subset=[m]); v = d[m].values
            c = np.percentile([W(v[s], v[~s]) for s in (half(d, rng) for _ in range(B))], 95)
            for g, parts in groups.items():
                pool = [ag[(ag.layout == l) & (ag.group == q)][m].dropna().values for q in parts]; ds = []
                for _ in range(B):
                    x = v[half(d, rng)]; k = rng.integers(0, len(pool), len(x))
                    ds.append(W(x, np.array([pool[j][rng.integers(len(pool[j]))] for j in k])))
                out[(g, l, m)] = np.median(ds) / c
    return out
rep = agents(D + "replication.csv"); pub = pd.read_csv(D + "rep_tiers.csv"); pub = pub[pub.tier == 1]
mine = rep.groupby(["layout", "group"])[list(MET)].mean().stack(); theirs = pub.set_index(["layout", "group", "metric"]).partner_mean
same = bool(np.allclose(mine.reindex(theirs.index).values, theirs.values)); print("partner means identical to the published ones:", same); assert same
G = {"Combined S2": ("Stochastic", "Reactive"), "Stochastic": ("Stochastic",), "Reactive": ("Reactive",)}
def check(title, path, mapping):
    q = pd.read_csv(path)
    for g, key in mapping.items():
        x = q[q.group == key] if "group" in q else q
        print(f"  published {title} {g}: " + "; ".join(f"{r.layout} {r.metric} {r.ratio:.2f}" for r in x.itertuples() if r.metric in MET))
def show(title, ag, groups):
    a, b = ratios(h, ag, np.random.default_rng(1), groups), ratios(h[[k not in EX for k in zip(h.layout, h.unit)]], ag, np.random.default_rng(1), groups)
    print("\n" + title)
    for g in groups:
        print(f"  {g}: pass with all games {sum(a[(g, l, m)] <= 1 for l in LAY for m in MET)}/9, without the 5 games {sum(b[(g, l, m)] <= 1 for l in LAY for m in MET)}/9")
        print("     " + "; ".join(f"{l} {m} {a[(g, l, m)]:.2f}->{b[(g, l, m)]:.2f}" for l in LAY for m in MET))
show("independent replication (2,304 games)", rep, G)
val = agents(D + "validate.csv", D + "validate_recovery.csv"); print("\nprimary groups:", val.groupby("group").size().to_dict())
rn = [g for g in val.group.unique() if g not in ("Stochastic", "Reactive")]
show("primary validation (2,016 games)", val, {**{g: (g,) for g in rn}, **G})
