"""Two tracks: does the ranking of released agents change when only partners count for whom recognition pays?

Value of knowing a partner = specialist - merged network without memory (partners_R.csv), known for the 10 fully trained partners per map.
Adaptation track = the K partner families per map with the highest value, robustness track = the K with the lowest.
Released agents are scored with the normal games of transplant.py, which played no part in choosing the partners. Three versions:
  final   the partners that defined the tracks
  mid     half-trained versions of the same families: never used to define the tracks, so an out-of-sample check
  both    all official versions of these families (main result)
Also: do partners that LOOK different (large loss with the wrong specialist, the diversity criterion) have a high value of recognition?"""
import os, sys
import numpy as np, pandas as pd
import analyze as A, sim
RES = A.RES


def main(K=3, B=4000, save=True):
    P = pd.read_csv(f"{RES}/tables/partners_R.csv"); C = A.cells(A.games("transplant", "*-R-*")); rng = np.random.default_rng(8); P["family"] = P.partner.str.split("_").str[0]
    P["diversity"] = P.specialist - P.wrong; P["value_rank"] = P.groupby("layout").headroom.rank(ascending=False, method="first"); T = dict(adaptation=P[P.value_rank <= K], robustness=P[P.value_rank > 10 - K], all=P); rows, V = [], {}
    for ver in ("both", "final", "mid"):
        for t, q in T.items():
            for m in sim.METHODS:                                   # one value per checkpoint number: mean over maps
                cols = {l: [c for c in C[l]["own"].columns if c.split("_")[0] in set(g.family) and (ver == "both" or c.endswith(ver))] for l, g in q.groupby("layout")}; f = lambda c: np.mean([C[l][c].loc[m][cols[l]].mean(1).to_numpy() for l in cols], 0); V[ver, t, m] = f("own")
                for w, v in (("score", f("own")), ("partner_memory", f("same") - f("other") if m in sim.MEMORY else np.zeros(5))): b = v[rng.integers(0, 5, (B, 5))].mean(1); rows.append(dict(version=ver, track=t, method=m, what=w, mean=v.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
        for o in [m for m in sim.MEMORY if m != "hsp"] + ["e3t"]:   # HSP against each other method; and how much this lead grows from the robustness to the adaptation track
            i, j = rng.integers(0, 5, (2, B, 5)); d = {t: (V[ver, t, "hsp"][i].mean(1) - V[ver, t, o][j].mean(1)) for t in T}; x = {t: V[ver, t, "hsp"].mean() - V[ver, t, o].mean() for t in T}
            for t in T: rows.append(dict(version=ver, track=t, method=o, what="hsp_lead", mean=x[t], lo=np.percentile(d[t], 2.5), hi=np.percentile(d[t], 97.5)))
            g = d["adaptation"] - d["robustness"]; rows.append(dict(version=ver, track="adaptation-robustness", method=o, what="hsp_lead", mean=x["adaptation"] - x["robustness"], lo=np.percentile(g, 2.5), hi=np.percentile(g, 97.5)))
    for t, q in T.items():                                          # what knowing the partner is worth on each track: mean over maps, partners resampled within maps
        v = [g.headroom.to_numpy() for _, g in q.groupby("layout")]; b = np.mean([x[rng.integers(0, len(x), (B, len(x)))].mean(1) for x in v], 0); rows.append(dict(version="final", track=t, method="specialists", what="value", mean=np.mean([x.mean() for x in v]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
    r = pd.DataFrame(rows); s = r[r.what == "score"]; r.loc[s.index, "rank"] = s.groupby(["version", "track"])["mean"].rank(ascending=False)
    z = P.groupby("layout")[["diversity", "headroom"]].transform(lambda v: (v - v.mean()) / v.std()); b = [z.iloc[i].corr().iloc[0, 1] for i in rng.integers(0, len(z), (2000, len(z)))]
    # all partners at once: does HSP's lead over the other methods with memory grow with the value of knowing the partner?
    L = [];
    for r_ in P.itertuples(): O = C[r_.layout]["own"][[c for c in C[r_.layout]["own"].columns if c.split("_")[0] == r_.family]].mean(1).groupby(level=0).mean(); L.append(O["hsp"] - O[["fcp", "mep", "traj", "cole"]].mean())
    P["lead"] = L; y = P.groupby("layout")[["lead", "headroom"]].transform(lambda v: (v - v.mean()) / v.std()); c = [y.iloc[i].corr().iloc[0, 1] for i in rng.integers(0, len(y), (2000, len(y)))]
    d = pd.DataFrame([dict(what="diversity vs value", n=len(z), mean=z.diversity.corr(z.headroom), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)), dict(what="HSP lead vs value", n=len(y), mean=y.lead.corr(y.headroom), lo=np.percentile(c, 2.5), hi=np.percentile(c, 97.5))])
    if save: r.to_csv(f"{RES}/tables/tracks_R.csv", index=False); d.to_csv(f"{RES}/tables/diversity_value.csv", index=False)
    return r, d, T


def robust():
    """the same comparison with other cut-offs and other versions of the partners"""
    rows = []
    for K in (3, 4, 5):
        r, _, _ = main(K, save=False)
        for ver in ("final", "mid", "both"):
            q = r[r.version == ver]; k = q[q.what == "score"].set_index(["track", "method"])["rank"]; d = q[(q.what == "hsp_lead") & (q.method == "mep")].set_index("track"); g = d.loc["adaptation-robustness"]
            rows.append(dict(K=K, version=ver, hsp_low=int(k["robustness", "hsp"]), hsp_high=int(k["adaptation", "hsp"]), e3t_low=int(k["robustness", "e3t"]), e3t_high=int(k["adaptation", "e3t"]), lead_low=d["mean"]["robustness"], lead_high=d["mean"]["adaptation"], shift=g["mean"], lo=g.lo, hi=g.hi))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/tracks_robust.csv", index=False); return t


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    if "robust" in sys.argv: print(robust().round(1).to_string(index=False)); sys.exit()
    for K in map(int, sys.argv[1:] or [3]):
        r, d, T = main(K, save=K == 3); print(K, "families per map; value of knowing them:", {t: round(q.groupby("layout").headroom.mean().mean(), 1) for t, q in T.items()})
        for ver in ("both", "final", "mid"):
            s = r[(r.what == "score") & (r.version == ver)]; print(ver); print(pd.concat([s.pivot(index="method", columns="track", values="mean").round(1), s.pivot(index="method", columns="track", values="rank").astype(int).add_prefix("rank_")], axis=1).sort_values("rank_all").to_string())
            h = r[(r.what == "hsp_lead") & (r.version == ver)].copy(); h["ci"] = h.apply(lambda q: f"{q['mean']:.1f} [{q.lo:.1f}, {q.hi:.1f}]", axis=1); print(h.pivot(index="method", columns="track", values="ci").to_string())
        print(d.round(2).to_string(index=False))
