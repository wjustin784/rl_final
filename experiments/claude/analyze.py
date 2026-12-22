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
    groups = {"all 5": sim.MEMORY, **{m: [m] for m in sim.MEMORY}, "other 4": [m for m in sim.MEMORY if m != "hsp"], "e3t": ["e3t"], "sp": ["sp"]}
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
    d = pd.concat(x, ignore_index=True); d = d[~d.policy.str.endswith("~")]      # memory-erased egos: see stale.py
    built = d.policy.isin(["adaptive", "generalist", "oracle", "merged"]); d["method"] = np.where(built, d.policy, d.policy.str[:-1]); rng = np.random.default_rng(0); rows = []
    for g, h in d.groupby("group"):
        for m, k in h.groupby("method"):
            cell = [v.groupby("policy").score.mean().to_numpy() if m in sim.METHODS else v.score.to_numpy() for _, v in k.groupby("layout")]     # unit: checkpoint (released) or game (built)
            b = np.mean([[v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)] for v in cell], 0)
            rows.append(dict(group=g, method=m, mean=np.mean([v.mean() for v in cell]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), **{l: v.score.mean() for l, v in k.groupby("layout")}))
        a = h[h.method == "adaptive"]; print(g, "changes per game", round(h.changes.mean(), 2), "identification", a.groupby("layout").hit.mean().round(2).to_dict())
    t = pd.DataFrame(rows).sort_values(["group", "mean"], ascending=[True, False]); t.to_csv(f"{RES}/tables/switching.csv", index=False); return t


def distilled(pool="R", which="all"):
    """learned adaptation: the two memory windows and the memoryless generalist, same partners. which: all | final (seen in training) | mid (never seen)"""
    d = games("distill", f"*-{pool}-*"); d = d[d.partner.str.endswith(which)] if which != "all" else d; C = cells(d); rows = []; ls = list(C); w = [m for m in ("w0", "w10", "w400") if m in set(d.method)]
    pick = lambda l, c, m: C[l][c][C[l][c].index.get_level_values(0) == m]
    for lay in ["mean"] + ls:
        L = ls if lay == "mean" else [lay]
        for m in w:
            add = lambda what, diff: rows.append(dict(pool=pool, which=which, layout=lay, method=m, what=what, **dict(zip(("mean", "lo", "hi"), boot(diff, 2000)[:3]))))
            add("own", [pick(l, "own", m) for l in L]); add("gain", [pick(l, "own", m) - pick(l, "own", "generalist").to_numpy() for l in L])
            if m == "w0": continue
            add("partner_memory", [pick(l, "same", m) - pick(l, "other", m) for l in L]); add("game_memory", [pick(l, "own", m) - pick(l, "same", m) for l in L]); add("all_memory", [pick(l, "own", m) - pick(l, "wipe", m) for l in L]); add("see_partner", [pick(l, "own", m) - pick(l, "ghost", m) for l in L])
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


def score_vs_memory(B=4000):
    """per released checkpoint: does a high score go with partner memory? correlation within maps (scores and memory centred and scaled per map)"""
    C = cells(games("transplant", "*-R-*")); E = pd.concat([pd.DataFrame(dict(memory=(C[l]["same"] - C[l]["other"]).mean(1), score=C[l]["own"].mean(1))).assign(layout=l) for l in C]).dropna().reset_index()
    z = E.groupby("layout")[["memory", "score"]].transform(lambda v: (v - v.mean()) / v.std()); rng = np.random.default_rng(4); r = z.memory.corr(z.score); b = [z.iloc[i].memory.corr(z.iloc[i].score) for i in rng.integers(0, len(z), (B, len(z)))]
    own = pd.concat([C[l]["own"].mean(1).groupby("method").mean().rename(l) for l in C], axis=1).mean(1); rank = own.rank(ascending=False).astype(int)
    E.to_csv(f"{RES}/tables/checkpoints_R.csv", index=False); t = pd.DataFrame(dict(method=own.index, score=own.values, rank=rank.values)).sort_values("rank"); t.to_csv(f"{RES}/tables/scores_R.csv", index=False)
    pd.DataFrame([dict(what="correlation", n=len(E), mean=r, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5))]).to_csv(f"{RES}/tables/score_vs_memory.csv", index=False); return t, r, np.percentile(b, [2.5, 97.5]), len(E)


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
        if released and pool == "R" and len(glob.glob(f"{RES}/transplant/{l}-R-*.npz")) >= 35:
            C = cells(games("transplant", l + "-R-*"))[l]["own"][list(d["cols"])]; best = C.mean(1).idxmax(); per[l]["best_released"] = C.loc[best].to_numpy(); per[l]["name"] = best
    for lay in ["mean"] + list(per):
        L = list(per) if lay == "mean" else [lay]
        for k in ("init", "best_released", "generalist", "specialist", "wrong"):
            if all(k in per[l] for l in L): m, lo, hi = boot1([per[l][k] for l in L]); rows.append(dict(pool=pool, layout=lay, what=k, mean=m, lo=lo, hi=hi))
        for name, a, b in (("headroom", "specialist", "generalist"), ("specialist-wrong", "specialist", "wrong"), ("generalist-wrong", "generalist", "wrong")):
            m, lo, hi = boot1([per[l][a] - per[l][b] for l in L]); rows.append(dict(pool=pool, layout=lay, what=name, mean=m, lo=lo, hi=hi))
    t = pd.DataFrame(rows); os.makedirs(RES + "/tables", exist_ok=True); t.to_csv(f"{RES}/tables/specialist_{pool}.csv", index=False); return t, per


def per_partner(pool="R"):
    """value of knowing each partner = specialist - merged network without memory (mean of its training runs; run1.. = each run on its own).
    Two independent halves of the games show how reliable it is"""
    rows = []
    for l in sim.LAYOUTS:
        f = f"{RES}/specialist/matrix-{l}-{pool}.npz"; g = [[f"{RES}/distill/{l}-{pool}-w0-{r}-{p}.npz" for p in (0, 1)] for r in (1, 2, 3)]; g = [q for q in g if all(map(os.path.exists, q))]
        if not os.path.exists(f) or not g: continue
        d = np.load(f); m, k = d["m"], len(d["cols"]); h = m.shape[2] // 2; w = [[pd.DataFrame(dict(p=x["partner"], s=x["score"])).groupby("p").s.mean() for x in map(np.load, q)] for q in g]
        for j, c in enumerate(map(str, d["cols"])):
            s = m[j, j]; a = np.array([[q[0][c], q[1][c]] for q in w])                                                # training run x half
            rows.append(dict(pool=pool, layout=l, partner=c, specialist=s.mean(), merged=a.mean(), ppo_generalist=m[k, j].mean(), wrong=np.delete(m[:k, j].mean(1), j).mean(), headroom=s.mean() - a.mean(), half1=s[:h].mean() - a[:, 0].mean(), half2=s[h:].mean() - a[:, 1].mean(), **{f"run{i+1}": s.mean() - v.mean() for i, v in enumerate(a)}))
    t = pd.DataFrame(rows).sort_values("headroom", ascending=False); t.to_csv(f"{RES}/tables/partners_{pool}.csv", index=False); return t


def merged(pool="R", B=4000):
    """the strongest generalist: all specialists merged into one policy without memory (distill.py, w0). Same partners for every row"""
    rng = np.random.default_rng(3); X = {}
    D = games("distill", f"*-{pool}-*"); A = games("adaptive", f"*-{pool}-*")
    for l in sim.LAYOUTS:
        d = np.load(f"{RES}/specialist/matrix-{l}-{pool}.npz"); cols = list(d["cols"]); m = d["m"].mean(2); k = len(cols); q = D[(D.layout == l) & D.partner.isin(cols)].groupby(["method", "cond", "partner"]).score.mean().unstack()[cols]; a = A[A.layout == l].groupby(["cond", "partner"]).score.mean().unstack()[cols]
        if "w0" not in q.index.get_level_values(0): continue
        s = np.diag(m[:k]); w0 = q.loc[("w0", "own")].to_numpy(); gen = w0 if w0.mean() >= m[k].mean() else m[k]       # the better single policy on this map
        x = dict(specialist=s, wrong=(m[:k].sum(0) - s) / (k - 1), generalist=m[k], merged=w0, best_single=gen, headroom=s - gen, headroom_ppo=s - m[k], built=a.loc["own"].to_numpy(), built_other=a.loc["other"].to_numpy(), built_memory=(a.loc["same"] - a.loc["other"]).to_numpy(), built_gain=a.loc["own"].to_numpy() - gen)
        if "w400" in q.index.get_level_values(0): x.update(learned=q.loc[("w400", "own")].to_numpy(), learned_memory=(q.loc[("w400", "same")] - q.loc[("w400", "other")]).to_numpy(), learned_gain=q.loc[("w400", "own")].to_numpy() - w0, learned_wipe=(q.loc[("w400", "own")] - q.loc[("w400", "wipe")]).to_numpy())
        X[l] = x
    rows = []
    for lay in ["mean"] + list(X):
        L = list(X) if lay == "mean" else [lay]
        for w in X[L[0]]:
            if all(w in X[l] for l in L): mm, lo, hi = boot1([X[l][w] for l in L]); rows.append(dict(pool=pool, layout=lay, what=w, mean=mm, lo=lo, hi=hi))
        num = [X[l]["best_single"] for l in L]; den = [X[l]["specialist"] for l in L]; J = [[rng.integers(0, len(v), len(v)) for v in num] for _ in range(B)]; b = [100 * np.mean([v[j].mean() for v, j in zip(num, jj)]) / np.mean([v[j].mean() for v, j in zip(den, jj)]) for jj in J]
        rows.append(dict(pool=pool, layout=lay, what="single_percent", mean=100 * np.mean([v.mean() for v in num]) / np.mean([v.mean() for v in den]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/merged_{pool}.csv", index=False); return t


def people():
    """is it worth knowing which person you play with? clones of 6 people per map"""
    X, rows = {}, []
    for l in sim.LAYOUTS:
        f = f"{RES}/people/{l}.npz"
        if os.path.exists(f): d = np.load(f); m = d["m"].mean(2); k = len(d["cols"]); s = np.diag(m[:k]); X[l] = dict(wrong=(m[:k].sum(0) - s) / (k - 1), merged=m[k], specialist=s, headroom=s - m[k], start=m[k + 1])
    for lay in ["mean"] + list(X):
        L = list(X) if lay == "mean" else [lay]
        for w in X[L[0]]: mm, lo, hi = boot1([X[l][w] for l in L]); rows.append(dict(layout=lay, what=w, mean=mm, lo=lo, hi=hi))
        r = 100 * np.mean([X[l]["merged"].mean() for l in L]) / np.mean([X[l]["specialist"].mean() for l in L]); rows.append(dict(layout=lay, what="single_percent", mean=r, lo=r, hi=r))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/people_H.csv", index=False); return t


def adaptive(pool="R"):
    d = games("adaptive", f"*-{pool}-*"); g = d.groupby(["layout", "partner", "cond"]).score.mean().unstack(); rows = []
    for lay in ["mean"] + sorted(d.layout.unique()):
        h = [v for l, v in g.groupby(level=0) if lay in ("mean", l)]
        for c in ("own", "same", "other", "generalist", "oracle"): m, lo, hi = boot1([v[c] for v in h]); rows.append(dict(pool=pool, layout=lay, what=c, mean=m, lo=lo, hi=hi))
        for n, a, b in (("partner_memory", "same", "other"), ("gain", "own", "generalist"), ("headroom", "oracle", "generalist"), ("game_memory", "own", "same")): m, lo, hi = boot1([v[a] - v[b] for v in h]); rows.append(dict(pool=pool, layout=lay, what=n, mean=m, lo=lo, hi=hi))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/adaptive_{pool}.csv", index=False); return t


def switching_value(B=4000):
    """what is knowing the partner worth when it keeps switching roles? specialist of the current partner, told at every step - better single policy.
    Unit: game. Also the agent that has to recognise the partner itself"""
    rng = np.random.default_rng(9); rows = []
    for g in ("Reactive", "Stochastic"):
        X = {}
        for f in glob.glob(f"{RES}/switching/*-{g}-built-*.npz"): d = np.load(f); X.setdefault(os.path.basename(f).split("-")[0], []).append(pd.DataFrame(dict(policy=d["policy"], score=d["score"])))
        if not X: continue
        X = {l: {p: q.score.to_numpy() for p, q in pd.concat(v).groupby("policy")} for l, v in X.items()}; dr = {l: {p: v[rng.integers(0, len(v), (B, len(v)))].mean(1) for p, v in x.items()} for l, x in X.items()}
        for lay in ["mean"] + list(X):
            L = list(X) if lay == "mean" else [lay]
            for w, a, b in (("oracle", "oracle", None), ("merged", "merged", None), ("generalist", "generalist", None), ("adaptive", "adaptive", None), ("value", "oracle", "single"), ("gain", "adaptive", "single")):
                top = {l: max(("merged", "generalist"), key=lambda p: X[l][p].mean()) for l in L}; get_ = lambda S, l, p, k: k(S[l][top[l] if p == "single" else p]); m = np.mean([X[l][a].mean() - (get_(X, l, b, np.mean) if b else 0) for l in L]); d = np.mean([dr[l][a] - (dr[l][top[l] if b == "single" else b] if b else 0) for l in L], 0); rows.append(dict(group=g, layout=lay, what=w, mean=m, lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), games=sum(len(X[l][a]) for l in L)))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/switching_value.csv", index=False); return t


def late():
    """partner memory of HSP when the donor's memory is 20 to 80 steps old, next to the normal transplant on the same maps"""
    C = cells(games("late", "*-R-*")); T = cells(games("transplant", "*-R-hsp-*")); rows = []
    for lay in ["mean"] + list(C):
        L = list(C) if lay == "mean" else [lay]
        for w, d in (("late", [(C[l]["same_late"] - C[l]["other_late"]) for l in L]), ("normal", [(T[l]["same"] - T[l]["other"]).loc[C[l]["own"].index] for l in L])): m, lo, hi, _ = boot(d); rows.append(dict(layout=lay, method="hsp", what=w, mean=m, lo=lo, hi=hi, checkpoints=sum(map(len, d))))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/late_R.csv", index=False); return t


def change():
    """the partner changes once, in the middle of the game: score afterwards, by what the ego remembers at that moment. Bins of 50 steps"""
    X = {}
    for f in sorted(glob.glob(RES + "/change/*.npz")):
        l, _, m, s, part = os.path.basename(f)[:-4].split("-"); d = np.load(f); names = np.array(list(sim.R_pool(l))); q = pd.DataFrame(d["score"], columns=[1, 2, 3, 4]).assign(all=d["score"].sum(1), cond=d["cond"], partner=names[d["a"]]); X.setdefault(l, []).append(q.groupby(["cond", "partner"]).mean().assign(method=m, seed=int(s)))
    X = {l: pd.concat(v).reset_index().set_index(["method", "seed", "partner", "cond"]) for l, v in X.items()}; full = [m for m in sim.MEMORY if all(len({s for k, s, *_ in x.index if k == m}) == 5 for x in X.values())]; rows = []
    G = {m: [m] for m in full}
    if len(full) == 5: G.update({"all 5": full, "other 4": [m for m in full if m != "hsp"]})
    for lay in ["mean"] + list(X):
        L = list(X) if lay == "mean" else [lay]
        for g, ms in G.items():
            for w, a, b in (("new-old", "new", "old"), ("new-forget", "new", "forget"), ("old-forget", "old", "forget"), ("keep-forget", "keep", "forget"), ("keep", "keep", None)):
                for k in ("all", 1, 2, 3, 4):
                    f = lambda l, c: X[l].xs(c, level="cond")[k].unstack("partner").loc[ms]; d = [f(l, a) - (f(l, b) if b else 0) for l in L]; m, lo, hi, _ = boot(d, 1000); rows.append(dict(layout=lay, method=g, what=w, bin=str(k), mean=m, lo=lo, hi=hi))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/change_R.csv", index=False); return t


def probe(steps=(100, 200, 300, 400), B=4000):
    """H4: how well can the partner be read from the memory, and from the current frame? mean over the later part of the game; unit: checkpoint"""
    x = []
    for f in sorted(glob.glob(RES + "/probe/*.npz")): l, _, m, s = os.path.basename(f)[:-4].split("-"); a = np.load(f); x += [dict(layout=l, method=m, seed=int(s), what=w, step=int(t), acc=a["acc"][i][j]) for i, w in enumerate(("memory", "frame")) for j, t in enumerate(a["times"])]
    d = pd.DataFrame(x); rng = np.random.default_rng(7); rows = []; e = d[d.step.isin(steps)].groupby(["what", "layout", "method", "seed"]).acc.mean()
    for w in ("memory", "frame"):
        for lay in ["mean"] + sorted(d.layout.unique()):
            v = [g.to_numpy() for l, g in e[w].groupby("layout") if lay in ("mean", l)]; b = np.mean([q[rng.integers(0, len(q), (B, len(q)))].mean(1) for q in v], 0); rows.append(dict(layout=lay, method="all 5", what=w, mean=np.mean([q.mean() for q in v]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
        for m, g in e[w].groupby("method"): rows.append(dict(layout="mean by method", method=m, what=w, mean=g.mean(), lo=np.nan, hi=np.nan))
    t = pd.DataFrame(rows); t.to_csv(f"{RES}/tables/probe.csv", index=False); d.groupby(["what", "layout", "step"]).acc.mean().unstack().round(3).to_csv(f"{RES}/tables/probe_steps.csv"); return t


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
        if "partners" + q in what: t = per_partner(q); print(t.round(1).to_string()); print("correlation of the two halves", round(t.half1.corr(t.half2), 2))
    for q in ("R", "H"):
        if "merged" + q in what: show(merged(q))
    if "people" in what: show(people())
    if "late" in what: show(late())
    if "value" in what: t = switching_value(); [(print(g), show(q)) for g, q in t.groupby("group")]
    if "change" in what:
        t = change(); t["ci"] = t.apply(lambda r: f"{r['mean']:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1); print(t[(t.bin == "all")].pivot(index=["layout", "method"], columns="what", values="ci").to_string()); print("new-old by 50 steps after the change"); print(t[(t.layout == "mean") & (t.what == "new-old")].pivot(index="method", columns="bin", values="ci").to_string())
    if "probe" in what: t = probe(); print((t.set_index(["layout", "method", "what"]) * 100).round(1).to_string()); print(pd.read_csv(f"{RES}/tables/probe_steps.csv").to_string(index=False))
    if "scores" in what: t, r, c, k = score_vs_memory(); print(t.round(1).to_string(index=False)); print(f"score vs partner memory over {k} checkpoint-map pairs: r = {r:.2f} [{c[0]:.2f}, {c[1]:.2f}]")
    if "quarters" in what: print(quarters().round(2).to_string())
    if "switching" in what: print(switching().round(1).to_string())
