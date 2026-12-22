"""Does partner memory explain who loses when partners switch roles? Two independent sets of games:
  partner memory   transplant.py, official partners, our batch simulator
  loss             the team's S2 ranking (filtered version of 15 December), original harness: score with official minus score with switching partners
Unit: released checkpoint on one map (75 with memory). Everything is centred and scaled within each map."""
import os, numpy as np, pandas as pd
import analyze as A, sim
RES = A.RES


def main(B=4000):
    d = pd.read_csv(os.path.join(sim.EXP, "results", "analysis", "filtered_20261215", "ranking", "episodes.csv")).rename(columns=dict(ego_seed="seed")); s = d.groupby(["layout", "method", "seed", "pool"]).reward.mean().unstack()
    C = A.cells(A.games("transplant", "*-R-*")); f = lambda a, b: pd.concat({l: (C[l][a] - C[l][b]).mean(1) for l in C}, names=["layout"])
    x = pd.DataFrame(dict(partner=f("same", "other"), game=f("own", "same"), see=f("own", "ghost"), score=pd.concat({l: C[l]["own"].mean(1) for l in C}, names=["layout"]))); x["reactive"] = s.R - s.Reactive; x["stochastic"] = s.R - s.Stochastic; x["official"] = s.R
    m = x.groupby(["layout", "method"]).mean().groupby("method").mean(); m.loc[["sp", "e3t"], ["partner", "game"]] = 0; m = m.sort_values("partner"); m.to_csv(f"{RES}/tables/stale_methods.csv")
    y = x[x.index.get_level_values("method").isin(sim.MEMORY)]; z = y.groupby("layout").transform(lambda v: (v - v.mean()) / v.std()); rng = np.random.default_rng(5); I = rng.integers(0, len(z), (B, len(z))); rows = []
    def partial(q, t, a, b): r = q[[t, a, b]].corr().to_numpy(); return (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    for t in ("reactive", "stochastic"):
        for name, g in [(k, lambda q, k=k: q[t].corr(q[k])) for k in ("partner", "game", "see", "score")] + [("partner | game", lambda q: partial(q, t, "partner", "game")), ("game | partner", lambda q: partial(q, t, "game", "partner"))]: b = [g(z.iloc[i]) for i in I[:1500]]; rows.append(dict(loss=t, predictor=name, r=g(z), lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5), n=len(z)))
        w = z[z.index.get_level_values("method") != "hsp"]; rows.append(dict(loss=t, predictor="partner, without HSP", r=w[t].corr(w.partner), lo=np.nan, hi=np.nan, n=len(w)))
        rows.append(dict(loss=t, predictor="7 methods, Spearman", r=m[t].corr(m.partner, method="spearman"), lo=np.nan, hi=np.nan, n=7))
    r = pd.DataFrame(rows); r.to_csv(f"{RES}/tables/stale_correlations.csv", index=False); return m, r


def cause(group="Reactive", B=4000):
    """2 x 2: memory (kept / erased at every step) x partners (fixed / switching). Loss with switching partners, with and without memory.
    Unit: checkpoint. The checkpoints of a method are resampled, the same ones on every map."""
    C = A.cells(A.games("transplant", "*-R-*")); x = []
    for l in C:
        for s in sim.SEEDS:
            f = f"{RES}/switching/{l}-{group}-released-{s}.npz"
            if not os.path.exists(f): continue
            a = np.load(f); v = pd.Series(a["score"]).groupby(a["policy"]).mean()
            for m in sim.METHODS: x.append(dict(layout=l, method=m, seed=s, fixed=C[l]["own"].loc[(m, s)].mean(), switching=v[f"{m}{s}"], fixed_erased=C[l]["wipe"].loc[(m, s)].mean() if m in sim.MEMORY else np.nan, switching_erased=v.get(f"{m}{s}~", np.nan)))
    x = pd.DataFrame(x); x["loss"] = x.fixed - x.switching; x["loss_erased"] = x.fixed_erased - x.switching_erased; x["caused"] = x.loss - x.loss_erased; x["percent"] = 100 * x.loss / x.fixed; x["percent_erased"] = 100 * x.loss_erased / x.fixed_erased; x["percent_caused"] = x.percent - x.percent_erased; x.to_csv(f"{RES}/tables/cause_{group}_checkpoints.csv", index=False)
    rng = np.random.default_rng(6); rows = []; full = [l for l, g in x.groupby("layout") if g.seed.nunique() == 5]; y = x[x.layout.isin(full)]
    for lay in ["mean"] + full:
        q = y if lay == "mean" else y[y.layout == lay]
        for g, ms in {**{m: [m] for m in sim.METHODS}, "all 5": sim.MEMORY, "other 4": [m for m in sim.MEMORY if m != "hsp"]}.items():
            for k in ("fixed", "switching", "fixed_erased", "switching_erased", "loss", "loss_erased", "caused", "percent", "percent_erased", "percent_caused"):
                t = [q[q.method == m].pivot_table(index="seed", columns="layout", values=k, dropna=False).mean(1).to_numpy() for m in ms]
                if any(len(v) == 0 or np.isnan(v).any() for v in t): continue
                b = np.mean([v[rng.integers(0, len(v), (B, len(v)))].mean(1) for v in t], 0); rows.append(dict(group=group, layout=lay, method=g, what=k, mean=np.mean([v.mean() for v in t]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
    r = pd.DataFrame(rows); r.to_csv(f"{RES}/tables/cause_{group}.csv", index=False); return r


if __name__ == "__main__":
    import sys
    if "cause" in sys.argv:
        for g in ("Reactive", "Stochastic"):
            if os.path.exists(f"{RES}/switching/random1-{g}-released-1.npz"): r = cause(g); print(g); print(r[r.layout == "mean"].pivot(index="method", columns="what", values="mean").round(1).to_string()); print(r[(r.what == "caused")].round(1).to_string(index=False))
    else: m, r = main(); print(m.round(1).to_string()); print(r.round(2).to_string(index=False))
