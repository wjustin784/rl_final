"""Numbers of the re-runs after the TA meeting. Every function returns tables; python rerun_numbers.py prints them and writes results/tables/ta_*.csv.
+- is the std over checkpoints (released agents, 5) or over training runs (ours, 3), after averaging over partners and the three maps.
[lo, hi] is a 95% bootstrap interval that resamples checkpoints or runs, and partners."""
import glob, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import analyze as A, sim, rerun as R          # analyze first: another folder on the path has a module of the same name
L3, MEM, ALL, RUN = sim.LAYOUTS, sim.MEMORY, sim.METHODS, [1, 2, 3]; B = 2000
NAME = dict(sp="SP", e3t="E3T", fcp="FCP", mep="MEP", traj="TrajeDi", hsp="HSP", cole="COLE", gru="GRU control")
only = lambda q, ms: q[q.index.get_level_values(0).isin(ms)]
pct = lambda x: tuple(np.percentile(x, [2.5, 97.5]))


def seeds(C, f, cols=None):
    """method x seed: mean over partners, then over maps"""
    f = f if callable(f) else (lambda q, c=f: q[c]); x = {l: f(q).dropna(how="all") for l, q in C.items()}
    return pd.concat([(x[l] if cols is None else x[l][cols[l]]).mean(axis=1) for l in x], axis=1).mean(axis=1).unstack("seed")


def contrast(C, pairs, groups):
    rows = []
    for g, ms in groups.items():
        for k, (a, b) in pairs.items():
            d = [only((q[a] - q[b]).dropna(how="all"), ms) for q in C.values()]; d = [q.apply(lambda r: r.fillna(r.mean()), axis=1) for q in d]
            if min(map(len, d)): m, lo, hi, _ = A.boot(d, B); s = seeds(C, lambda q: only((q[a] - q[b]).dropna(how="all"), ms)); rows.append(dict(group=g, what=k, mean=m, lo=lo, hi=hi, sd=s.mean(axis=0).std() if len(s) > 1 else s.iloc[0].std(), runs="/".join(f"{v:.1f}" for v in s.mean(axis=0))))
    return pd.DataFrame(rows)


def raw(C): return pd.concat({c: pd.DataFrame(dict(mean=(s := seeds(C, c)).mean(axis=1), sd=s.std(axis=1))) for c in next(iter(C.values()))}, axis=1)


def headroom(pool):
    H = R.headroom(pool); S, G, W = (H[[f"{w}{r}" for r in RUN]].to_numpy().reshape(3, 10, 3) for w in ("spec", "gen", "wrong")); rng = np.random.default_rng(0); out = []
    for _ in range(B):
        x = []
        for m in range(3): j, a, b = rng.integers(0, 10, 10), rng.integers(0, 3, 3), rng.integers(0, 3, 3); x.append((S[m][j][:, a].mean(), G[m][j][:, b].mean(), W[m][j][:, a].mean()))
        out.append(x)
    out = np.array(out); s, g, w = out.mean(1).T; rows = []
    per = lambda X: X.mean((0, 1)); D = S - G; mid = lambda X: X.mean()
    for k, v, dr in (("specialist", per(S), s), ("PPO generalist", per(G), g), ("wrong specialist", per(W), w), ("headroom", per(D), s - g), ("% from wrong to right", 100 * (per(G) - per(W)) / (per(S) - per(W)), 100 * (g - w) / (s - w)), ("generalist / specialist %", 100 * per(G) / per(S), 100 * g / s)): rows.append(dict(what=k, mean=v.mean(), sd=v.std(ddof=1), lo=pct(dr)[0], hi=pct(dr)[1], runs="/".join(f"{q:.1f}" for q in v)))
    for m, l in enumerate(L3): v = D[m].mean(0); rows.append(dict(what=f"headroom {l}", mean=v.mean(), sd=v.std(ddof=1), lo=pct(out[:, m, 0] - out[:, m, 1])[0], hi=pct(out[:, m, 0] - out[:, m, 1])[1], runs="/".join(f"{q:.1f}" for q in v)))
    # is the choice of partners stable? choose the top/bottom 5 with two runs, measure with the third
    q = []
    for r in range(3):
        o = [k for k in range(3) if k != r]
        for m in range(3): e = np.argsort(-D[m][:, o].mean(1)); q.append((r, D[m][e[:5], r].mean(), D[m][e[5:], r].mean()))
    q = pd.DataFrame(q, columns=["run", "high", "low"]).groupby("run").mean()
    rows += [dict(what=f"{k} partners, chosen with two runs, measured with the third", mean=q[k].mean(), sd=q[k].std(), runs="/".join(f"{x:.1f}" for x in q[k])) for k in ("high", "low")]
    rows.append(dict(what="correlation of a partner's headroom between runs", mean=np.mean([np.corrcoef(D[:, :, a].ravel(), D[:, :, b].ravel())[0, 1] for a, b in ((0, 1), (0, 2), (1, 2))])))
    return pd.DataFrame(rows), H


def ranking(pool):
    """scores of the released agents with low / high headroom partners. K partners per map on each side"""
    H = pd.concat([R.headroom(p) for p in pool]).set_index(["layout", "partner"]); C = A.cells(A.games("transplant", "*-R-*")); C = {l: {"own": C[l]["own"]} for l in L3}; rows, sh = [], []; rng = np.random.default_rng(3)
    for K in ((3, 4, 5) if len(pool) == 1 else (5, 10)):
        v = H.v; side = dict(high={l: list(v[l].nlargest(K).index) for l in L3}, low={l: list(v[l].nsmallest(K).index) for l in L3}); side["all"] = {l: list(v[l].index) for l in L3}
        for w, cols in side.items():
            s = seeds(C, "own", cols); p = seeds(C, lambda q, i=iter(L3): (lambda l: (q["own"][cols[l]] / H.spec[l][cols[l]]).clip(upper=1))(next(i)), None)
            for m in ALL: rows.append(dict(K=K, side=w, method=m, mean=s.loc[m].mean(), sd=s.loc[m].std(), rank=int(s.mean(axis=1).rank(ascending=False)[m]), brprox=100 * p.loc[m].mean(), br_sd=100 * p.loc[m].std(), br_rank=int(p.mean(axis=1).rank(ascending=False)[m])))
        X = {(m, w, l): C[l]["own"].loc[m][side[w][l]].to_numpy() for m in ALL for w in ("high", "low") for l in L3}; dr = {m: np.zeros((B, 2)) for m in ALL}; Y = {(m, w, l): 100 * np.minimum(1, X[m, w, l] / H.spec[l][side[w][l]].to_numpy()) for m, w, l in X}; db = {m: np.zeros((B, 2)) for m in ALL}
        for b in range(B):
            for l in L3:
                j = {w: rng.integers(0, K, K) for w in ("high", "low")}
                for m in ALL:
                    i = rng.integers(0, 5, 5)
                    for z, w in enumerate(("high", "low")): dr[m][b, z] += X[m, w, l][np.ix_(i, j[w])].mean() / 3; db[m][b, z] += Y[m, w, l][np.ix_(i, j[w])].mean() / 3
        pt = {m: [np.mean([X[m, w, l].mean() for l in L3]) for w in ("high", "low")] for m in ALL}
        for m in ALL:
            if m == "mep": continue
            d = dr[m] - dr["mep"]; e = np.subtract(pt[m], pt["mep"]); sh.append(dict(K=K, method=m, high=e[0], h_lo=pct(d[:, 0])[0], h_hi=pct(d[:, 0])[1], low=e[1], l_lo=pct(d[:, 1])[0], l_hi=pct(d[:, 1])[1], shift=e[0] - e[1], lo=pct(d[:, 0] - d[:, 1])[0], hi=pct(d[:, 0] - d[:, 1])[1]))
            d = db[m] - db["mep"]; e = np.array([np.mean([Y[m, w, l].mean() - Y["mep", w, l].mean() for l in L3]) for w in ("high", "low")]); sh.append(dict(K=K, method=m + " BR-Prox", high=e[0], h_lo=pct(d[:, 0])[0], h_hi=pct(d[:, 0])[1], low=e[1], l_lo=pct(d[:, 1])[0], l_hi=pct(d[:, 1])[1], shift=e[0] - e[1], lo=pct(d[:, 0] - d[:, 1])[0], hi=pct(d[:, 0] - d[:, 1])[1]))
        top = np.argmax(np.stack([dr[m][:, 0] for m in ALL]), 0); sh.append(dict(K=K, method="how often first on high: " + ", ".join(f"{NAME[m]} {100 * np.mean(top == i):.0f}%" for i, m in enumerate(ALL) if np.mean(top == i) > .01)))
    return pd.DataFrame(rows), pd.DataFrame(sh)


def played(tag):
    x = []
    for f in sorted(glob.glob(f"{R.OUT}/{tag}*.npz")): t, l, part = os.path.basename(f)[:-4].split("-"); d = np.load(f); x.append(pd.DataFrame(dict(tag=t, layout=l, policy=d["policy"], score=d["score"], changes=float(d["changes"]))))
    return pd.concat(x, ignore_index=True)


def s2():
    d = played("s2"); d[["kind", "run"]] = d.policy.str.split(":", expand=True); rng = np.random.default_rng(5); rows = []
    for t, g in d.groupby("tag"):
        kinds = [k for k in ("oracle", "family", "generalist") if k in set(g.kind)]; X = {(k, l): [q.score.to_numpy() for _, q in h.groupby("run")] for (k, l), h in g.groupby(["kind", "layout"])}
        dr = {k: np.array([np.mean([np.mean([rng.choice(X[k, l][r], len(X[k, l][r])).mean() for r in rng.integers(0, len(X[k, l]), len(X[k, l]))]) for l in L3]) for _ in range(1000)]) for k in kinds}
        run = {k: np.array([[q.mean() for q in X[k, l]] for l in L3]) for k in kinds}
        for k in kinds: rows.append(dict(tag=t, changes=g.changes.mean(), what=k, mean=run[k].mean(), sd=run[k].mean(0).std(ddof=1) if run[k].shape[1] > 1 else np.nan, lo=pct(dr[k])[0], hi=pct(dr[k])[1]))
        for k in kinds[:-1]: v = run[k] - run["generalist"]; rows.append(dict(tag=t, changes=g.changes.mean(), what=f"{k} - generalist", mean=v.mean(), sd=v.mean(0).std(ddof=1) if v.shape[1] > 1 else np.nan, lo=pct(dr[k] - dr["generalist"])[0], hi=pct(dr[k] - dr["generalist"])[1], maps="/".join(f"{q:.1f}" for q in v.mean(1))))
    return pd.DataFrame(rows)


def view():
    C = A.cells(A.games("rerun_view", "*")); G = {**{m: [m] for m in ALL + ["gru"]}, "all 5": MEM, "other 4": [m for m in MEM if m != "hsp"], "all 7": ALL}
    a = contrast({l: {c: only(q[c], ALL + ["gru"]) for c in q} for l, q in C.items()}, dict(see_now=("own", "now"), old_ghost=("own", "both")), G); b = contrast(C, dict(memory=("msame", "mother"), wrong_memory_total=("own", "mother")), {k: v for k, v in G.items() if k not in ("sp", "e3t", "all 7")}); return raw(C), pd.concat([a, b])


def gru():
    C = A.cells(A.games("distill", "*-R-w400-*")); F = {l: {c: q[[k for k in q if k.endswith("final")]] for c, q in v.items()} for l, v in C.items()}; V = A.cells(A.games("rerun_view", "*-gru-*")); V = {l: {c: q[[k for k in q if k.endswith("final")]] for c, q in v.items()} for l, v in V.items()}
    P = dict(memory=("same", "other"), game_memory=("own", "same"), all_memory=("own", "wipe"), old_ghost=("own", "ghost")); r = pd.concat({"trained partners": raw(F), "all 20": raw(C)})
    return r.reset_index(), pd.concat([contrast(F, P, dict(gru=["w400"])).assign(partners="trained"), contrast(C, P, dict(gru=["w400"])).assign(partners="all 20"), contrast(V, dict(see_now=("own", "now"), view_memory=("msame", "mother")), dict(gru=["gru"])).assign(partners="trained")])


def late():
    C = A.cells(A.games("late", "*-R-*")); T = A.cells(A.games("transplant", "*-R-*")); G = {**{m: [m] for m in MEM}, "other 4": [m for m in MEM if m != "hsp"]}
    return raw(C), pd.concat([contrast(C, dict(late=("same_late", "other_late")), G), contrast({l: {c: only(q[c].dropna(how="all"), MEM) for c in ("same", "other")} for l, q in T.items()}, dict(normal=("same", "other")), G)])


def change():
    x = []
    for f in sorted(glob.glob(A.RES + "/change/*.npz")): l, _, m, s, _ = os.path.basename(f)[:-4].split("-"); d = np.load(f); x.append(pd.DataFrame(dict(layout=l, method=m, seed=int(s), partner=np.array(list(sim.R_pool(l)))[d["a"]], cond=d["cond"], score=d["score"].sum(1))))
    C = A.cells(pd.concat(x)); return raw(C), contrast(C, dict(new_old=("new", "old"), keep_new=("keep", "new")), {**{m: [m] for m in MEM}, "other 4": [m for m in MEM if m != "hsp"]})


def cross():
    d = played("cross"); d["run"] = d.policy.str[-1].astype(int); d["method"] = d.policy.str.rstrip("0123456789").str.rstrip(":"); d[["side", "mode"]] = d.tag.str.split("_", expand=True)[[1, 2]]; e = d.groupby(["side", "mode", "method", "run"]).apply(lambda q: q.groupby("layout").score.mean().mean()).rename("score")
    t = e.groupby(["side", "mode", "method"]).agg(["mean", "std"]).reset_index(); r = t[t.method.isin(ALL)].groupby(["side", "mode"])["mean"].rank(ascending=False); t["rank"] = r; ch = d.groupby(["side", "mode"]).changes.mean(); rng = np.random.default_rng(9); X = {k: q.groupby("run").score.apply(np.array).tolist() for k, q in d.groupby(["side", "mode", "method", "layout"])}; rows = []
    def draw(m, s, o, ix): return np.mean([np.mean([rng.choice(X[s, o, m, l][i], len(X[s, o, m, l][i])).mean() for i in ix[l]]) for l in L3])
    pt = lambda m, s, o: t[(t.side == s) & (t["mode"] == o) & (t.method == m)]["mean"].item()
    for a, b in (("hsp", "mep"), ("e3t", "mep"), ("fcp", "mep"), ("oracle", "generalist")):
        n = 3 if a == "oracle" else 5; dr = np.zeros((1000, 4)); cells = [(s, o) for s in ("low", "high") for o in ("fixed", "s2")]
        for q in range(1000):
            ia, ib = ({l: rng.integers(0, n, n) for l in L3} for _ in range(2)); dr[q] = [draw(a, s, o, ia) - draw(b, s, o, ib) for s, o in cells]
        p = np.array([pt(a, s, o) - pt(b, s, o) for s, o in cells]); rows += [dict(pair=f"{a} - {b}", what=f"{s} {o}", mean=p[i], lo=pct(dr[:, i])[0], hi=pct(dr[:, i])[1]) for i, (s, o) in enumerate(cells)]
        for w, f in (("effect of high headroom", lambda v: (v[..., 2] + v[..., 3] - v[..., 0] - v[..., 1]) / 2), ("effect of switching", lambda v: (v[..., 1] + v[..., 3] - v[..., 0] - v[..., 2]) / 2)): rows.append(dict(pair=f"{a} - {b}", what=w, mean=f(p), lo=pct(f(dr))[0], hi=pct(f(dr))[1]))
    return t, pd.DataFrame(rows), ch


def warm():
    C = A.cells(A.games("rerun_warm", "*")); return raw(C), contrast(C, dict(known_unknown=("known", "unknown"), unknown_fresh=("unknown", "fresh"), known_fresh=("known", "fresh")), {**{m: [m] for m in MEM + ["gru"]}, "all 5": MEM})


def probe():
    """partner read from the memory / the current frame (chance 5%), and how much the action probabilities change when the memory is swapped"""
    x = []
    for f in sorted(glob.glob(A.RES + "/probe/*.npz")): l, _, m, s = os.path.basename(f)[:-4].split("-"); a = np.load(f); x += [dict(layout=l, method=m, seed=int(s), step=int(t), memory=100 * a["acc"][0][j], frame=100 * a["acc"][1][j]) for j, t in enumerate(a["times"])]
    d = pd.DataFrame(x); d["diff"] = d.memory - d.frame; e = d[d.step >= 100].groupby(["method", "layout", "seed"])[["memory", "frame", "diff"]].mean(); rng = np.random.default_rng(7); rows = []
    for m in ["all 5"] + MEM: q = (e if m == "all 5" else e.loc[[m]]).to_numpy(); b = np.array([q[rng.integers(0, len(q), len(q))].mean(0) for _ in range(B)]); rows.append(dict(method=m, memory=q[:, 0].mean(), frame=q[:, 1].mean(), diff=q[:, 2].mean(), lo=pct(b[:, 2])[0], hi=pct(b[:, 2])[1], positive=f"{(q[:, 2] > 0).sum()}/{len(q)}"))
    return pd.DataFrame(rows), d.groupby("step")[["memory", "frame"]].mean().reset_index()


FN = dict(headroom_R=lambda: headroom("R"), headroom_M=lambda: headroom("M"), ranking_R=lambda: ranking("R"), ranking_M=lambda: ranking("M"), ranking_RM=lambda: ranking("RM"), s2=s2, view=view, gru=gru, late=late, change=change, cross=cross, warm=warm, probe=probe)
def one(k): r = FN[k](); return k, r if isinstance(r, tuple) else (r,)


if __name__ == "__main__":
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 300, "display.max_colwidth", 90)
    with Pool(6) as p:
        for k, r in p.imap(one, sys.argv[1:] or list(FN), chunksize=1):
            for i, t in enumerate(r):
                t = t.to_frame() if isinstance(t, pd.Series) else t; t.to_csv(f"{A.RES}/tables/ta_{k}{'' if i == 0 else i}.csv", index=not isinstance(t.index, pd.RangeIndex)); print(f"\n== {k}{i}"); print(t.round(1).to_string(index=not isinstance(t.index, pd.RangeIndex)) if not (k.startswith("headroom") and i == 1) else "")
