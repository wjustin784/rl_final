"""Numbers of the five open questions (rerun2.py), with the same statistics as rerun_numbers.py. python rerun2_numbers.py [names] writes results/tables/tb_*.csv"""
import glob, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import analyze as A, sim, rerun as R, rerun_numbers as N
L3, MEM, ALL, RUN, B, pct = N.L3, N.MEM, N.ALL, N.RUN, 2000, N.pct; stem = lambda f: os.path.basename(f)[:-4]
def sides(K=5): H = R.headroom("R"); return {w: {l: list(getattr(H[H.layout == l].set_index("partner").v, f)(K).index) for l in L3} for w, f in (("high", "nlargest"), ("low", "nsmallest"))}
def cells(d, v): return {l: {c: h.pivot_table(index=["method", "seed"], columns="partner", values=v) for c, h in g.groupby("cond")} for l, g in d.groupby("layout")}


def boot(diff, B=B, seed=0):
    """analyze.boot with matrix products: checkpoints are resampled within a method, partners by bias family; the draws are counts"""
    rng = np.random.default_rng(seed); out = 0
    for q in diff:
        me = q.index.get_level_values(0).to_numpy(); fam = np.unique([c.split("_")[0] for c in q.columns], return_inverse=True)[1]; W = np.zeros((B, len(me)))
        for m in np.unique(me): i = np.flatnonzero(me == m); W[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), B)
        F = fam.max() + 1; P = rng.multinomial(F, np.full(F, 1 / F), B)[:, fam]; out = out + np.einsum("bi,ij,bj->b", W, q.to_numpy(), P) / W.sum(1) / P.sum(1)
    out = out / len(diff); return float(np.mean([q.to_numpy().mean() for q in diff])), *pct(out), out
A.boot = lambda diff, B=B, seed=0: boot(diff, 2000, seed)


def twogames():
    """item 1: known - unknown (same first partner or not), by part of the second game and by headroom of the partner"""
    out = []
    for f in glob.glob(A.RES + "/rerun2/warm2-*.npz"): _, l, m, s = stem(f).split("-"); a = np.load(f); d = pd.DataFrame({k: a[k] for k in ("partner", "seat", "cond", "game")}).assign(layout=l, method=m, seed=int(s)); x = a["score"]; d["first_half"], d["whole_game"], d["steps_1_100"] = x[:, :4].sum(1), x.sum(1), x[:, :2].sum(1); out.append(d)
    d = pd.concat(out); S = sides(); rows = []; G = {**{m: [m] for m in ["bayes", "gru"] + MEM}, "all 5": MEM}
    for w in ("high", "low", "all"):
        q = d if w == "all" else pd.concat([d[(d.layout == l) & d.partner.isin(S[w][l])] for l in L3])
        for v in ("first_half", "whole_game", "steps_1_100"): rows.append(N.contrast(cells(q, v), dict(known_unknown=("known", "unknown"), known_fresh=("known", "fresh")), G).assign(partners=w, part=v))
    t = d.groupby(["layout", "method", "seed", "cond"])[["first_half", "whole_game"]].mean().groupby(["method", "seed", "cond"]).mean().groupby(["method", "cond"]).agg(["mean", "std"]).reset_index(); t.columns = [" ".join(c).strip() for c in t.columns]; return pd.concat(rows), t


def selfplay():
    """item 2: score with a copy of itself against BR-Prox with low and high headroom partners"""
    s = pd.DataFrame([dict(layout=(p := stem(f).split("-"))[1], method=p[2], seed=int(p[3]), selfplay=np.load(f)["score"].mean(), stuck=100 * (np.load(f)["score"] <= 40).mean()) for f in glob.glob(A.RES + "/rerun2/self-*.npz")])
    H = R.headroom("R").set_index(["layout", "partner"]); C = A.cells(A.games("transplant", "*-R-*")); S = sides(); x = []
    for l in L3:
        o = C[l]["own"]
        for w, cols in {**{w: S[w][l] for w in S}, "all": S["high"][l] + S["low"][l]}.items(): x.append(pd.DataFrame(dict(score=o[cols].mean(axis=1), brprox=100 * (o[cols] / H.spec[l][cols]).clip(upper=1).mean(axis=1))).assign(layout=l, side=w))
    x = pd.concat(x).reset_index().pivot_table(index=["layout", "method", "seed"], columns="side", values=["score", "brprox"]); x.columns = [f"{a}_{b}" for a, b in x.columns]; d = s.merge(x.reset_index(), on=["layout", "method", "seed"]); m = d.groupby(["method", "seed"]).mean(numeric_only=True).groupby("method").agg(["mean", "std"]); t = pd.DataFrame(index=m.index)
    for c in ("selfplay", "stuck", "score_all", "score_low", "score_high", "brprox_all", "brprox_low", "brprox_high"): t[c], t[c + "_sd"] = m[c]["mean"], m[c]["std"]; t[c + "_rank"] = t[c].rank(ascending=False).astype(int)
    rng = np.random.default_rng(1); rows = []; rk = lambda x: np.argsort(np.argsort(x, -1), -1).astype(float); sp = lambda a, b: np.mean([np.corrcoef(rk(x), rk(y))[0, 1] for x, y in zip(np.atleast_2d(a), np.atleast_2d(b))])
    def draws(e): i = rng.integers(0, len(e), (B, len(e))); x, y = rk(e[i, 0]), rk(e[i, 1]); x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True); return (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
    for v in ("score_all", "brprox_low", "brprox_high"):
        for nm, ms in (("35 agents", ALL), ("without SP (30)", [k for k in ALL if k != "sp"])):
            q = [g[["selfplay", v]].to_numpy() for _, g in d[d.method.isin(ms)].groupby("layout")]; dr = np.mean([draws(e) for e in q], 0); rows.append(dict(pair=f"self-play vs {v}", agents=nm, rank_correlation=np.mean([sp(*e.T) for e in q]), lo=pct(dr)[0], hi=pct(dr)[1], maps="/".join(f"{sp(*e.T):.2f}" for e in q)))
    return t.sort_values("selfplay", ascending=False).reset_index(), pd.DataFrame(rows), d.round(2)


def newagents():
    """item 3: the memory transplant on the GRU without partner information, the GRU trained by PPO, and the same with the memory off"""
    d = A.games("rerun2_transplant", "*"); G = {k: [k] for k in ("neg", "rl", "rl0")}; P = dict(same_other=("same", "other"), own_wipe=("own", "wipe"), own_same=("own", "same"), own_ghost=("own", "ghost")); rows, raw = [], []
    for w, q in (("trained partners", d[d.partner.str.endswith("final")]), ("half-trained partners", d[d.partner.str.endswith("mid")])): C = A.cells(q); rows.append(N.contrast(C, P, G).assign(partners=w)); r = N.raw(C); r.columns = [f"{a} {b}" for a, b in r.columns]; raw.append(r.reset_index().assign(partners=w)); D = [C[l]["own"].loc["rl"] - C[l]["own"].loc["rl0"] for l in L3]; D = [x.assign(method="rl-rl0").set_index("method", append=True).swaplevel() for x in D]; m, lo, hi, _ = A.boot(D, B); v = np.mean([x.mean(axis=1).to_numpy() for x in D], 0); rows.append(pd.DataFrame([dict(group="rl - rl0", what="own", mean=m, lo=lo, hi=hi, sd=v.std(ddof=1), runs="/".join(f"{k:.1f}" for k in v), partners=w)]))
    return pd.concat(rows), pd.concat(raw)


def why():
    """item 5: loss when the partner changes, with and without erasing the memory at every change, and what the two players do"""
    out = []
    for f in glob.glob(A.RES + "/rerun2/why*.npz"):
        k, l, _ = stem(f).split("-"); a = np.load(f); e = a["events"]; out.append(pd.DataFrame(dict(mode=int(k[3]), layout=l, method=a["method"], seed=a["seed"], reset=a["reset"].astype(int), score=a["score"].sum(1), stuck=100. * (a["score"].sum(1) <= 40), same_job=100 * a["same_side"] / np.maximum(1, a["both_have_side"]), still=a["still"], pause=a["longest_pause"], changes=a["changes"], ego_onion=e[:, 0, 0], ego_pot=e[:, 0, 1], ego_deliver=e[:, 0, 4], mate_pot=e[:, 1, 1], mate_deliver=e[:, 1, 4])))
    d = pd.concat(out); V = ["score", "stuck", "same_job", "still", "pause", "ego_onion", "ego_pot", "ego_deliver", "mate_pot", "mate_deliver"]; e = d.groupby(["mode", "reset", "method", "seed", "layout"])[V].mean()
    m = e.groupby(["mode", "reset", "method", "seed"]).mean(); t = m.groupby(["mode", "reset", "method"]).agg(["mean", "std"]); t.columns = [f"{a} {b}" for a, b in t.columns]; ch = d.groupby("mode").changes.mean(); rng = np.random.default_rng(2); rows = []; oth = [k for k in ALL if k not in ("hsp", "sp")]; mem4 = [k for k in MEM if k != "hsp"]
    q = e.groupby(["mode", "reset", "method", "seed"]).mean(); g = lambda i, r, k, v: q[v].loc[i, r, k].to_numpy(); I = {k: rng.integers(0, 5, (B, 5)) for k in ALL}          # one value per checkpoint, mean over the maps
    def row(name, v, X): dr = sum(w * x[I[k]].mean(1) for k, w, x in X); rows.append(dict(what=name, value=v, mean=sum(w * x.mean() for _, w, x in X), lo=pct(dr)[0], hi=pct(dr)[1]))
    for i in (1, 2, 3, 4):
        for v in ("score", "stuck", "same_job", "still", "pause", "ego_pot", "ego_deliver", "mate_pot", "mate_deliver"):
            D = {k: g(i, 0, k, v) - g(0, 0, k, v) for k in ALL}
            for k in ALL: row(f"mode {i}: change {k}", v, [(k, 1, D[k])])
            row(f"mode {i}: HSP change - mean change of the other five without SP", v, [("hsp", 1, D["hsp"])] + [(k, -1 / len(oth), D[k]) for k in oth])
        for k in MEM: a, z, c_ = g(0, 0, k, "score"), g(i, 0, k, "score"), g(i, 1, k, "score"); row(f"mode {i}: {k} loss, memory kept", "score", [(k, 1, a - z)]); row(f"mode {i}: {k} loss, memory erased at every change", "score", [(k, 1, a - c_)]); row(f"mode {i}: {k} erased - kept", "score", [(k, 1, c_ - z)])
    c = e.xs(0, level="reset"); w = (c.loc[4] - c.loc[0]).reset_index(); w = w[w.method != "sp"]; co = []
    for v in ("stuck", "same_job", "still", "pause", "ego_pot", "ego_deliver"): z = w[["score", v]] - w.groupby("layout")[["score", v]].transform("mean"); y = w[["score", v]] - w.groupby(["layout", "method"])[["score", v]].transform("mean"); co.append(dict(behaviour=v, r_with_score_change=z.score.corr(z[v]), r_within_method=y.score.corr(y[v])))
    M = e.xs(0, level="reset").groupby(["mode", "method", "layout"])[V].mean().reset_index(); return t.reset_index(), pd.DataFrame(rows), pd.DataFrame(co), ch.reset_index(), M


def s2all():
    """item 6: S2 with all 20 partners; the generalist was trained with all 20"""
    d = pd.concat([pd.DataFrame(dict(mode=int(stem(f)[4]), layout=stem(f).split("-")[1], policy=(a := np.load(f))["policy"], score=a["score"], changes=float(a["changes"]))) for f in glob.glob(A.RES + "/rerun/s2rm*.npz")]); d[["kind", "run"]] = d.policy.str.split(":", expand=True); rng = np.random.default_rng(5); rows = []
    for i, g in d.groupby("mode"):
        X = {(k, l): [q.score.to_numpy() for _, q in h.groupby("run")] for (k, l), h in g.groupby(["kind", "layout"])}; K = ("oracle", "generalist_RM"); dr = {k: np.array([np.mean([np.mean([rng.choice(X[k, l][r], len(X[k, l][r])).mean() for r in rng.integers(0, 3, 3)]) for l in L3]) for _ in range(1000)]) for k in K}; run = {k: np.array([[q.mean() for q in X[k, l]] for l in L3]) for k in K}
        for k in K: rows.append(dict(mode=i, changes=g.changes.mean(), what=k, mean=run[k].mean(), sd=run[k].mean(0).std(ddof=1), lo=pct(dr[k])[0], hi=pct(dr[k])[1]))
        v = run[K[0]] - run[K[1]]; q = dr[K[0]] - dr[K[1]]; rows.append(dict(mode=i, changes=g.changes.mean(), what="headroom", mean=v.mean(), sd=v.mean(0).std(ddof=1), lo=pct(q)[0], hi=pct(q)[1], runs="/".join(f"{x:.1f}" for x in v.mean(0)), maps="/".join(f"{x:.1f}" for x in v.mean(1))))
    return pd.DataFrame(rows)


def budget():
    """headroom when both sides are trained for longer (budget.py). spec1x/gen1x: the re-runs; gen2x_rl0: the memory-off network of rerun2.py; the others: results/budget"""
    H = R.headroom("R"); H["side"] = np.where(H.groupby("layout").v.rank(ascending=False, method="first") <= 5, "high", "low"); X = {"spec 1x": H[["spec1", "spec2", "spec3"]].to_numpy(), "gen 1x": H[["gen1", "gen2", "gen3"]].to_numpy()}; I = pd.MultiIndex.from_frame(H[["layout", "partner"]])
    d = A.games("rerun2_transplant", "*-rl0-*"); d = d[(d.cond != "ghost") & d.partner.str.endswith("final")]; X["gen 2x (rl0)"] = d.groupby(["layout", "partner", "seed"]).score.mean().unstack("seed").reindex(I).to_numpy()
    for k, x in (("gen", 1), ("gen", 2), ("gen", 4), ("spec", 1), ("spec", 2)):
        fs = {(l, r): glob.glob(f"{A.RES}/budget/eval-{l}-{'generalist' if k == 'gen' else '*_final'}-{x}x-{r}.npz") for l in L3 for r in RUN}
        if all(len(v) == (1 if k == "gen" else 10) for v in fs.values()): X[f"{k} {x}x" + (" (new games)" if x == 1 else "")] = pd.concat([pd.DataFrame(dict(layout=l, run=r, partner=(z := np.load(f))["partner"], score=z["score"].mean(1))) for (l, r), v in fs.items() for f in v]).set_index(["layout", "partner", "run"]).score.unstack("run").reindex(I).to_numpy()
    lay = H.layout.to_numpy(); side = H.side.to_numpy(); rng = np.random.default_rng(0); rows = []; per = lambda v, sel: np.mean([v[sel & (lay == l)].mean(0) for l in L3 if (sel & (lay == l)).any()], 0)          # one number per run: mean over partners, then over maps
    def draws(v, sel, rr): out = 0; [out := out + np.einsum("bi,ij,bj->b", w / w.sum(1, keepdims=True), v[q], rr / 3) for q, w in PW[sel]]; return out / len(PW[sel])
    SETS = [("all", side != ""), ("high", side == "high"), ("low", side == "low")] + [(l, lay == l) for l in L3]; PW = {n: [(np.flatnonzero(m & (lay == l)), None) for l in L3 if (m & (lay == l)).any()] for n, m in SETS}; PW = {n: [(q, rng.multinomial(len(q), np.full(len(q), 1 / len(q)), B)) for q, _ in v] for n, v in PW.items()}
    for n, m in SETS:
        W = {k: rng.multinomial(3, np.full(3, 1 / 3), B) for k in X}
        for k, v in X.items(): q = per(v, m); dr = draws(v, n, W[k]); rows.append(dict(partners=n, what=k, mean=q.mean(), sd=q.std(ddof=1), lo=pct(dr)[0], hi=pct(dr)[1], runs="/".join(f"{x:.1f}" for x in q)))
        for a, b in (("spec 1x", "gen 1x"), ("spec 1x", "gen 2x (rl0)"), ("spec 1x", "gen 2x"), ("spec 2x", "gen 2x"), ("spec 2x", "gen 2x (rl0)"), ("spec 2x", "gen 4x"), ("spec 1x", "gen 4x")):
            if a in X and b in X: q = per(X[a], m) - per(X[b], m); dr = draws(X[a], n, W[a]) - draws(X[b], n, W[b]); rows.append(dict(partners=n, what=f"{a} - {b}", mean=q.mean(), sd=q.std(ddof=1), lo=pct(dr)[0], hi=pct(dr)[1], runs="/".join(f"{x:.1f}" for x in q), maps="/".join(f"{(X[a] - X[b])[m & (lay == l)].mean():.1f}" for l in L3 if (m & (lay == l)).any())))
    for a, b in (("spec 1x", "gen 1x"), ("spec 2x", "gen 2x"), ("spec 2x", "gen 4x")):          # halves chosen with two runs and measured with the third
        if a in X and b in X:
            D = X[a] - X[b]; q = np.array([[np.mean([D[(i := np.flatnonzero(lay == l))[np.argsort(-D[i][:, [k for k in range(3) if k != r]].mean(1))[z]], r].mean() for l in L3]) for r in range(3)] for z in (slice(0, 5), slice(5, 10))])
            for w, v in zip(("high, chosen with two runs", "low, chosen with two runs"), q): rows.append(dict(partners=w, what=f"{a} - {b}", mean=v.mean(), sd=v.std(ddof=1), runs="/".join(f"{x:.1f}" for x in v)))
            rows.append(dict(partners="all", what=f"correlation over partners with the first training: {a} - {b}", mean=np.corrcoef((X["spec 1x"] - X["gen 1x"]).mean(1), D.mean(1))[0, 1]))
    t = H[["layout", "partner", "side"]].copy()
    for k, v in X.items(): t[k] = v.mean(1); t[k + " sd"] = v.std(1, ddof=1)
    for a, b in (("spec 1x", "gen 1x"), ("spec 2x", "gen 2x"), ("spec 2x", "gen 4x")):
        if a in X and b in X: t[f"{a} - {b} sd"] = (X[a] - X[b]).std(1, ddof=1)
    return pd.DataFrame(rows), t


def wrong():
    """the specialists 2x with the partners of the others: mean over partners, then maps; one value per training"""
    d = pd.concat([pd.DataFrame(dict(layout=(p := stem(f).split("-"))[1], run=int(p[4]), partner=(a := np.load(f))["partner"], score=a["score"].mean(1))) for f in glob.glob(A.RES + "/budget/wrong-*.npz")]); v = d.groupby(["run", "layout", "partner"]).score.mean().groupby(["run", "layout"]).mean().groupby("run").mean(); return pd.DataFrame([dict(what="wrong specialist 2x", mean=v.mean(), sd=v.std(), runs="/".join(f"{x:.1f}" for x in v), games=len(d) * 4)])


def budget_s2():
    """the S2 oracle at five speeds with the longer-trained networks ('oracle:21' = specialists 2x, run 1; 'generalist:42' = generalist 4x, run 2); same method as s2all"""
    d = pd.concat([pd.DataFrame(dict(mode=int(stem(f)[8]), layout=stem(f).split("-")[1], policy=(a := np.load(f))["policy"], score=a["score"], changes=float(a["changes"]))) for f in glob.glob(A.RES + "/budget/s2budget*.npz")]); k = d.policy.str.split(":", expand=True); d["kind"] = k[0] + " " + k[1].str[0] + "x"; d["run"] = k[1].str[1]; rng = np.random.default_rng(6); rows = []
    for i, g in d.groupby("mode"):
        X = {(k, l): [q.score.to_numpy() for _, q in h.groupby("run")] for (k, l), h in g.groupby(["kind", "layout"])}; K = sorted({k for k, _ in X}); dr = {k: np.array([np.mean([np.mean([rng.choice(X[k, l][r], len(X[k, l][r])).mean() for r in rng.integers(0, 3, 3)]) for l in L3]) for _ in range(1000)]) for k in K}; run = {k: np.array([[q.mean() for q in X[k, l]] for l in L3]) for k in K}
        for k in K: rows.append(dict(mode=i, changes=g.changes.mean(), what=k, mean=run[k].mean(), sd=run[k].mean(0).std(ddof=1), lo=pct(dr[k])[0], hi=pct(dr[k])[1]))
        for b in K[:2]: v = run["oracle 2x"] - run[b]; q = dr["oracle 2x"] - dr[b]; rows.append(dict(mode=i, changes=g.changes.mean(), what=f"oracle 2x - {b}", mean=v.mean(), sd=v.mean(0).std(ddof=1), lo=pct(q)[0], hi=pct(q)[1], runs="/".join(f"{x:.1f}" for x in v.mean(0)), maps="/".join(f"{x:.1f}" for x in v.mean(1))))
    return pd.DataFrame(rows)


def split_long():
    """the low / high comparison of the released agents again (section 2.2), with the partners grouped by the longer-trained networks and BR-Prox against the specialists 2x"""
    import rerun_numbers as N
    t = budget()[1]; g = "gen 4x" if "gen 4x" in t else "gen 2x"; old = R.headroom; R.headroom = lambda pool: t.assign(v=t["spec 2x"] - t[g], spec=t["spec 2x"]); r = N.ranking("R"); R.headroom = old; return r[0].assign(generalist=g), r[1].assign(generalist=g)


def who():
    """what the overall BR-Prox hides: (a) BR-Prox of the released agents on low / high headroom partners, (b) how much each agent uses its memory of the partner, (c) the split with E3T instead of the PPO generalist"""
    t = budget()[1]; g = "gen 4x" if "gen 4x" in t else "gen 2x"; H0 = R.headroom("R").set_index(["layout", "partner"]); C = A.cells(A.games("transplant", "*-R-*")); V = A.cells(A.games("rerun_view", "*")); rng = np.random.default_rng(5); rows = []; NM = {"mep": "MEP", "fcp": "FCP", "traj": "TrajeDi", "hsp": "HSP", "cole": "COLE", "e3t": "E3T", "sp": "SP"}
    draw = lambda n: rng.multinomial(n, np.full(n, 1 / n), B) / n; add = lambda part, base, K, what, x, b: rows.append(dict(part=part, yardstick=base, K=K, what=what, mean=x, lo=pct(b)[0], hi=pct(b)[1]))
    e3 = {(l, k): C[l]["own"].loc["e3t"][k].mean() for l in L3 for k in H0.v[l].index}; T = t.set_index(["layout", "partner"]) if "layout" in t else t; E = pd.Series(e3)
    base = {"PPO generalist": (H0.v, H0.spec), f"PPO generalist, longest training ({g})": (T["spec 2x"] - T[g], T["spec 2x"]), "E3T": (H0.spec - E.reindex(H0.index), H0.spec), "E3T, specialists 2x": (T["spec 2x"] - E.reindex(T.index), T["spec 2x"])}
    for name, (v, spec) in base.items():
        for K in (3, 4, 5):
            S = {w: {l: list(getattr(v[l], f)(K).index) for l in L3} for w, f in (("high", "nlargest"), ("low", "nsmallest"))}; S["all"] = {l: list(v[l].index) for l in L3}; pt, bt = {}, {}
            for w in S:
                for m in ALL:
                    for u in ("score", "BR-Prox"): pt[m, w, u] = 0.; bt[m, w, u] = np.zeros(B)
                for l in L3:
                    P = draw(len(S[w][l]))
                    for m in ALL:
                        x = C[l]["own"].loc[m][S[w][l]].to_numpy(); W = draw(5)
                        for u, y in (("score", x), ("BR-Prox", 100 * np.minimum(1, x / spec[l][S[w][l]].to_numpy()))): pt[m, w, u] += y.mean() / 3; bt[m, w, u] += np.einsum("bi,ij,bj->b", W, y, P) / 3
            for u in ("score", "BR-Prox"):
                for w in S: rk = pd.Series({m: pt[m, w, u] for m in ALL}).rank(ascending=False); [add(f"{u} {w} (rank {int(rk[m])})", name, K, NM[m], pt[m, w, u], bt[m, w, u]) for m in ALL]
                for m in ALL: add(f"{u} high - low", name, K, NM[m], pt[m, "high", u] - pt[m, "low", u], bt[m, "high", u] - bt[m, "low", u])
                for m in ("mep", "fcp", "traj"):
                    for w in S: add(f"{u} {w}", name, K, f"HSP - {NM[m]}", pt["hsp", w, u] - pt[m, w, u], bt["hsp", w, u] - bt[m, w, u])
                    add(f"{u} high - low", name, K, f"HSP - {NM[m]}", (pt["hsp", "high", u] - pt["hsp", "low", u]) - (pt[m, "high", u] - pt[m, "low", u]), (bt["hsp", "high", u] - bt["hsp", "low", u]) - (bt[m, "high", u] - bt[m, "low", u]))
    for part, X, a, b in (("wrong partner only in the memory", V, "msame", "mother"), ("same - other", C, "same", "other")):
        pt, bt = {m: 0. for m in MEM}, {m: np.zeros(B) for m in MEM}
        for l in L3:
            D = (X[l][a] - X[l][b]).dropna(how="all"); fam = np.unique([c.split("_")[0] for c in D.columns], return_inverse=True)[1]; F = fam.max() + 1; P = rng.multinomial(F, np.full(F, 1 / F), B)[:, fam].astype(float); P /= P.sum(1, keepdims=True)
            for m in MEM: x = D.loc[m].to_numpy(); pt[m] += x.mean() / 3; bt[m] += np.einsum("bi,ij,bj->b", draw(len(x)), x, P) / 3
        for m in MEM: add(part, "", 0, NM[m], pt[m], bt[m])
        for m in MEM:
            if m != "hsp": add(part, "", 0, f"HSP - {NM[m]}", pt["hsp"] - pt[m], bt["hsp"] - bt[m])
        o = [m for m in MEM if m != "hsp"]; add(part, "", 0, "HSP - mean of the other four", pt["hsp"] - np.mean([pt[m] for m in o]), bt["hsp"] - np.mean([bt[m] for m in o], 0))
    return pd.DataFrame(rows).round(3)


FN = dict(who=who, wrong=wrong, split_long=split_long, budget_s2=budget_s2, budget=budget, twogames=twogames, selfplay=selfplay, newagents=newagents, why=why, s2all=s2all)
def one(k): r = FN[k](); return k, r if isinstance(r, tuple) else (r,)
if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200); K = sys.argv[1:] or list(FN)
    with Pool(min(3, len(K))) as p:
        for k, ts in p.imap(one, K):
            for i, t in enumerate(ts): t.round(4).to_csv(f"{A.RES}/tables/tb_{k}{i or ''}.csv", index=False)
            print("done", k, flush=True)
