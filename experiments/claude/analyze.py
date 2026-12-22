"""All numbers of the report. Unit of analysis: ego checkpoint x partner; both are resampled in every bootstrap."""
import glob, json, os, sys
import numpy as np, pandas as pd
import sim
RES = os.path.join(sim.HERE, "results")


def games(folder, pattern="*"):
    x = []
    for f in sorted(glob.glob(os.path.join(RES, folder, pattern + ".npz"))):
        l, p, m, s, part = os.path.basename(f)[:-4].split("-"); a = np.load(f)
        x.append(pd.DataFrame(dict(layout=l, pool=p, method=m, seed=int(s), partner=a["partner"], seat=a["seat"], cond=a["cond"], score=a["score"])))
    return pd.concat(x, ignore_index=True)


def cells(d):
    """layout -> cond -> array (method x seed, partner) of mean scores"""
    return {l: {c: h.pivot_table(index=["method", "seed"], columns="partner", values="score") for c, h in g.groupby("cond")} for l, g in d.groupby("layout")}


def boot(diff, B=4000, seed=0):
    """diff: list (one per layout) of DataFrames ego x partner. Mean over layouts; resample seeds within method, and partners
    by bias family (mid and final of one bias agent go together). Returns mean, lo, hi, draws"""
    rng = np.random.default_rng(seed); out = np.zeros(B); pre = []
    for q in diff:
        meth = q.index.get_level_values(0).to_numpy(); fam = np.array([c.split("_")[0] for c in q.columns]); pre.append((q.to_numpy(), [np.flatnonzero(meth == m) for m in np.unique(meth)], [np.flatnonzero(fam == f) for f in np.unique(fam)]))
    for b in range(B):
        t = 0
        for v, M, Fm in pre:
            i = np.concatenate([rng.choice(m, len(m)) for m in M]); j = np.concatenate([Fm[k] for k in rng.integers(0, len(Fm), len(Fm))]); t += v[np.ix_(i, j)].mean()
        out[b] = t / len(pre)
    return float(np.mean([v.mean() for v, _, _ in pre])), *map(float, np.percentile(out, [2.5, 97.5])), out


def transplant(pool="R"):
    d = games("transplant", f"*-{pool}-*"); print(pool, len(d), "games", d.groupby("layout").seed.count().to_dict())
    if pool == "T": d["partner"] = "p" + d.groupby(["layout", "seed"]).partner.transform(lambda x: x.map({k: i for i, k in enumerate(sorted(x.unique()))})).astype(str)   # each ego has its own partners
    C = cells(d); rows = []
    mem = lambda q: q[q.index.get_level_values(0).isin(sim.MEMORY)]
    contrasts = dict(partner_memory=("same", "other"), game_memory=("own", "same"), all_memory=("own", "wipe"), see_partner=("own", "ghost"))
    groups = {"all 5": sim.MEMORY, **{m: [m] for m in sim.MEMORY}, "e3t": ["e3t"], "sp": ["sp"]}
    for lay in ["mean"] + list(C):
        L = list(C) if lay == "mean" else [lay]
        for g, ms in groups.items():
            for k, (a, b) in contrasts.items():
                if k != "see_partner" and g in ("e3t", "sp"): continue
                diff = []
                for l in L:
                    q = (C[l][a] - C[l][b]).dropna(how="all"); q = q[q.index.get_level_values(0).isin(ms)]
                    if len(q): diff.append(q)
                if diff:
                    m, lo, hi, _ = boot(diff, 2000); rows.append(dict(layout=lay, group=g, contrast=k, mean=m, lo=lo, hi=hi, egos=sum(map(len, diff)), own=float(np.mean([C[l]["own"][C[l]["own"].index.get_level_values(0).isin(ms)].to_numpy().mean() for l in L]))))
    t = pd.DataFrame(rows); os.makedirs(RES + "/tables", exist_ok=True); t.to_csv(f"{RES}/tables/transplant{'' if pool == 'R' else '_' + pool}.csv", index=False); return t


def rate(pool="R", B=4000):
    """adaptation rate = partner memory of the released agents / what knowing the partner is worth; same partners in both, resampled together"""
    C = cells(games("transplant", f"*-{pool}-*")); per = specialists(pool)[1]; rng = np.random.default_rng(1); X = []
    for l in per:
        cols = list(np.load(f"{RES}/specialist/matrix-{l}-{pool}.npz")["cols"]); q = (C[l]["same"] - C[l]["other"])[cols].dropna(); q = q[q.index.get_level_values(0).isin(sim.MEMORY)]; meth = q.index.get_level_values(0).to_numpy()
        X.append((q.to_numpy(), per[l]["specialist"] - per[l]["generalist"], [np.flatnonzero(meth == m) for m in np.unique(meth)]))
    num, den = np.zeros(B), np.zeros(B)
    for b in range(B):
        for v, h, M in X:
            i = np.concatenate([rng.choice(m, len(m)) for m in M]); j = rng.integers(0, len(h), len(h)); num[b] += v[np.ix_(i, j)].mean() / len(X); den[b] += h[j].mean() / len(X)
    n, d = np.mean([v.mean() for v, _, _ in X]), np.mean([h.mean() for _, h, _ in X]); r = num / den
    t = pd.DataFrame([dict(pool=pool, what="partner_memory", mean=n, lo=np.percentile(num, 2.5), hi=np.percentile(num, 97.5)), dict(pool=pool, what="headroom", mean=d, lo=np.percentile(den, 2.5), hi=np.percentile(den, 97.5)), dict(pool=pool, what="rate_percent", mean=100 * n / d, lo=100 * np.percentile(r, 2.5), hi=100 * np.percentile(r, 97.5))])
    t.to_csv(f"{RES}/tables/rate_{pool}.csv", index=False); return t


def switching():
    x = []
    for f in sorted(glob.glob(RES + "/switching/*.npz")):
        l, g, _, part = os.path.basename(f)[:-4].split("-"); a = np.load(f); x.append(pd.DataFrame(dict(layout=l, group=g, policy=a["policy"], score=a["score"], hit=float(a["hit"]), changes=float(a["changes"]), part=part)))
    d = pd.concat(x, ignore_index=True); built = d.policy.isin(["adaptive", "generalist", "oracle"]); d["method"] = np.where(built, d.policy, d.policy.str[:-1]); rng = np.random.default_rng(0); rows = []
    for g, h in d.groupby("group"):
        for m, k in h.groupby("method"):
            cell = [v.groupby("policy").score.mean().to_numpy() if m in sim.METHODS else v.score.to_numpy() for _, v in k.groupby("layout")]     # unit: checkpoint (released) or game (built)
            b = np.mean([[v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)] for v in cell], 0)
            rows.append(dict(group=g, method=m, mean=np.mean([v.mean() for v in cell]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), **{l: v.score.mean() for l, v in k.groupby("layout")}))
        a = h[h.method == "adaptive"]; print(g, "changes per game", round(h.changes.mean(), 2), "identification", a.groupby("layout").hit.mean().round(2).to_dict())
    t = pd.DataFrame(rows).sort_values(["group", "mean"], ascending=[True, False]); t.to_csv(f"{RES}/tables/switching.csv", index=False); return t


def distilled(pool="R", which="all"):
    """learned adaptation: the two memory windows and the memoryless generalist, same partners. which: all | final (seen in training) | mid (never seen)"""
    d = games("distill", f"*-{pool}-*"); d = d[d.partner.str.endswith(which)] if which != "all" else d; C = cells(d); rows = []; ls = list(C); w = ["w10", "w400"]
    pick = lambda l, c, m: C[l][c][C[l][c].index.get_level_values(0) == m]
    for lay in ["mean"] + ls:
        L = ls if lay == "mean" else [lay]
        for m in w:
            add = lambda what, diff: rows.append(dict(pool=pool, which=which, layout=lay, method=m, what=what, **dict(zip(("mean", "lo", "hi"), boot(diff, 2000)[:3]))))
            add("own", [pick(l, "own", m) for l in L]); add("partner_memory", [pick(l, "same", m) - pick(l, "other", m) for l in L]); add("game_memory", [pick(l, "own", m) - pick(l, "same", m) for l in L]); add("all_memory", [pick(l, "own", m) - pick(l, "wipe", m) for l in L]); add("see_partner", [pick(l, "own", m) - pick(l, "ghost", m) for l in L])
            add("gain", [pick(l, "own", m) - pick(l, "own", "generalist").to_numpy() for l in L])
        x = [pick(l, "own", "generalist") for l in L]; r = boot(x, 2000)[:3]; rows.append(dict(pool=pool, which=which, layout=lay, method="generalist", what="own", mean=r[0], lo=r[1], hi=r[2]))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/distill_{pool}_{which}.csv", index=False); return t


def quarters(pool="R"):
    """partner memory per quarter of the game: does knowing the partner start to pay later?"""
    x = []
    for f in sorted(glob.glob(f"{RES}/transplant/*-{pool}-*.npz")):
        l, _, m, s, _ = os.path.basename(f)[:-4].split("-"); a = np.load(f)
        if m in sim.MEMORY: x.append([l, m, s] + list(a["quarter"][a["cond"] == "same"].mean(0) - a["quarter"][a["cond"] == "other"].mean(0)))
    t = pd.DataFrame(x, columns=["layout", "method", "seed", "q1", "q2", "q3", "q4"]); g = t.groupby(["layout", "method", "seed"])[["q1", "q2", "q3", "q4"]].mean(); m = g.groupby("layout").mean().mean(); se = g.groupby("layout").sem().pow(2).sum().pow(.5) / g.index.get_level_values(0).nunique()
    t = pd.DataFrame(dict(quarter=[1, 2, 3, 4], mean=m.to_numpy(), se=se.to_numpy())); t.to_csv(f"{RES}/tables/quarters_{pool}.csv", index=False); return t


def identify(pool="R"):
    """how fast does the built agent recognise its partner? share of games in which the most probable type is the right one"""
    rows = []
    for l in sim.LAYOUTS:
        r = [np.load(f)["right"] for f in glob.glob(f"{RES}/adaptive/{l}-{pool}-*.npz")]
        if r: r = np.mean(r, 0); rows += [dict(pool=pool, layout=l, step=t + 1, correct=r[t, 0], confident=r[t, 1]) for t in range(len(r))]
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/identify_{pool}.csv", index=False); return t


def boot1(x, B=4000, seed=0):
    """x: list (one per layout) of vectors, one value per partner (bias family or person). Resample partners within layout."""
    rng = np.random.default_rng(seed); x = [np.asarray(v, float) for v in x]
    d = np.mean([[v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)] for v in x], 0)
    return float(np.mean([v.mean() for v in x])), *map(float, np.percentile(d, [2.5, 97.5]))


def specialists(pool="R", released=True):
    """what is knowing the partner worth? specialist - generalist, per partner; games of the evaluation matrix only"""
    rows, per = [], {}
    for l in sim.LAYOUTS:
        f = f"{RES}/specialist/matrix-{l}-{pool}.npz"
        if not os.path.exists(f): continue
        d = np.load(f); m = d["m"].mean(2); k = len(d["cols"]); spec, gen, init = np.diag(m[:k]), m[k], m[k + 1]; wrong = (m[:k].sum(0) - spec) / (k - 1); per[l] = dict(specialist=spec, generalist=gen, init=init, wrong=wrong)
        if released and pool == "R":
            C = cells(games("transplant", l + "-R-*"))[l]["own"][list(d["cols"])]; best = C.mean(1).idxmax(); per[l]["best_released"] = C.loc[best].to_numpy(); per[l]["name"] = best
    for lay in ["mean"] + list(per):
        L = list(per) if lay == "mean" else [lay]
        for k in ("init", "best_released", "generalist", "specialist", "wrong"):
            if k in per[L[0]]: m, lo, hi = boot1([per[l][k] for l in L]); rows.append(dict(pool=pool, layout=lay, what=k, mean=m, lo=lo, hi=hi))
        for name, a, b in (("headroom", "specialist", "generalist"), ("specialist-wrong", "specialist", "wrong"), ("generalist-wrong", "generalist", "wrong")):
            m, lo, hi = boot1([per[l][a] - per[l][b] for l in L]); rows.append(dict(pool=pool, layout=lay, what=name, mean=m, lo=lo, hi=hi))
    t = pd.DataFrame(rows); os.makedirs(RES + "/tables", exist_ok=True); t.to_csv(f"{RES}/tables/specialist_{pool}.csv", index=False); return t, per


def per_partner(pool="R"):
    """headroom of every partner. The games are split in two halves: one half picks the partners with the most headroom, the other half scores them"""
    rows = []
    for l in sim.LAYOUTS:
        f = f"{RES}/specialist/matrix-{l}-{pool}.npz"
        if not os.path.exists(f): continue
        d = np.load(f); m, k = d["m"], len(d["cols"]); h = m.shape[2] // 2; i = np.arange(k); D = lambda x: x[i, i].mean(-1) - x[k].mean(-1)
        rows += [dict(pool=pool, layout=l, partner=str(d["cols"][j]), specialist=m[j, j].mean(), generalist=m[k, j].mean(), headroom=D(m)[j], half1=D(m[:, :, :h])[j], half2=D(m[:, :, h:])[j], wrong=np.delete(m[:k, j].mean(1), j).mean()) for j in range(k)]
    t = pd.DataFrame(rows).sort_values("headroom", ascending=False); t.to_csv(f"{RES}/tables/partners_{pool}.csv", index=False); return t


def longgen():
    import torch
    rows = []
    for l in sim.LAYOUTS:
        f = f"{RES}/specialist/{l}-generalistlong.pt"
        if os.path.exists(f):
            d = torch.load(f, weights_only=True); a, b = d["eval_before"].float().numpy().mean(1), d["eval"].float().numpy().mean(1); m = np.load(f"{RES}/specialist/matrix-{l}-R.npz"); s = np.diag(m["m"].mean(2)[:len(m["cols"])])
            rows.append(dict(layout=l, generalist=a.mean(), generalist_long=b.mean(), specialist=s.mean(), headroom=s.mean() - a.mean(), headroom_long=s.mean() - b.mean()))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/longgen.csv", index=False); return t


def adaptive(pool="R"):
    d = games("adaptive", f"*-{pool}-*"); g = d.groupby(["layout", "partner", "cond"]).score.mean().unstack(); rows = []
    for lay in ["mean"] + sorted(d.layout.unique()):
        h = [v for l, v in g.groupby(level=0) if lay in ("mean", l)]
        for c in ("own", "same", "other", "generalist", "oracle"): m, lo, hi = boot1([v[c] for v in h]); rows.append(dict(pool=pool, layout=lay, what=c, mean=m, lo=lo, hi=hi))
        for n, a, b in (("partner_memory", "same", "other"), ("gain", "own", "generalist"), ("headroom", "oracle", "generalist"), ("game_memory", "own", "same")): m, lo, hi = boot1([v[a] - v[b] for v in h]); rows.append(dict(pool=pool, layout=lay, what=n, mean=m, lo=lo, hi=hi))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/adaptive_{pool}.csv", index=False); return t


def show(t, key="what"):
    t = t.copy(); t["ci"] = t.apply(lambda r: f"{r['mean']:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1); print(t.pivot(index=key, columns="layout", values="ci").reindex(t[key].drop_duplicates()).to_string())


if __name__ == "__main__":
    what = sys.argv[1:] or ["transplant"]
    for q, k in (("R", "transplant"), ("H", "transplantH"), ("T", "transplantT")):
        if k in what:
            t = transplant(q); p = t[t.layout == "mean"].copy(); p["ci"] = p.apply(lambda r: f"{r['mean']:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1); print(p.pivot(index="group", columns="contrast", values="ci").to_string()); show(t[t.group == "all 5"] if q != "T" else t[t.group == "fcp"], "contrast")
    for q in ("R", "H"):
        if "spec" + q in what: show(specialists(q)[0])
        if "adaptive" + q in what: show(adaptive(q)); i = identify(q); print(i[i.step.isin([10, 25, 50, 100, 200, 400])].pivot(index="step", columns="layout", values="correct").round(2).to_string())
        if "rate" + q in what: print(rate(q).round(2).to_string())
    for q in ("R", "H"):
        if "distill" + q in what:
            for h in (("all", "final", "mid") if q == "R" else ("all",)):
                t = distilled(q, h); p = t[t.layout == "mean"].copy(); p["ci"] = p.apply(lambda r: f"{r['mean']:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1); print(q, h); print(p.pivot(index="what", columns="method", values="ci").to_string())
    for q in ("R", "H"):
        if "partners" + q in what: t = per_partner(q); print(t.round(1).to_string()); p = t.headroom.clip(lower=0); print("share of the headroom held by the top 3 partners", round(p[:3].sum() / p.sum(), 2), "of", len(t))
    if "longgen" in what: print(longgen().round(1).to_string())
    if "quarters" in what: print(quarters().round(2).to_string())
    if "switching" in what: print(switching().round(1).to_string())
