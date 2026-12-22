"""What if we cut the games by single action (get onion, place onion, get dish, get soup, deliver) instead of by job? Post-hoc, report only (2026-12-20).

  python -W ignore -m s3.v3.by_action people                                   the metrics come out the same; speed and path of people per action
  python -W ignore -m s3.v3.by_action run results/s3a_v3_by_action_v1.csv rhy_ bias      the games of the formal likeness run once more (same seeds), written down per action
  python -W ignore -m s3.v3.by_action report results/s3a_v3_by_action_v1.csv   people, S3-A and R per action

Cooking is not in the list: the soup starts by itself when the third onion goes into the pot, nobody spends a step on it.
"""
import sys
import numpy as np, pandas as pd
from s3 import metrics as M
from s3.games import KEY, LAYOUTS
from s3.h3a import COUNTS, MIN_SUB, add_terms

ACTIONS = {"O": ("get onion", "place onion"), "D": ("get dish", "get soup", "deliver")}
ALL = [a for v in ACTIONS.values() for a in v]
TERMS = {"m": "speed", "LM": "path", "LT": "overall", "e": "free"}


def leg(log, i, lab, a, b, lay):
    """Counts of the steps a..b, where b is the interaction that ends the action. L = shortest way from where the action starts to where it ends + the interaction."""
    node = lambda t: (tuple(int(v) for v in log.pos[t, i]), int(log.ori[t, i]))
    c = np.bincount(lab["cls"][a:b + 1], minlength=6)
    return dict(L=lay.dist(node(a), node(b)) + 1, M=int(c[M.EFF]), T=b + 1 - a, W_pot=int(c[M.W_POT]), W_coll=int(c[M.W_COLL]), W_stay=int(c[M.W_STAY]), W_wall=int(c[M.W_WALL]), W_int=int(c[M.W_INT]))


def legs(log, i):
    """One row per action inside the standard, kept subtasks, and the subtask itself for comparison."""
    lay, lab = M.get_layout(log.layout), M.label_steps(log, i); out = []
    for k, q in enumerate(q for q in M.subtasks(log, i, lab) if q["std"] and q["kept"]):
        hits = [t for t in range(q["t0"], q["t1"] + 1) if log.ev[t, i]]
        for a, start, end in zip(ACTIONS[q["side"]], [q["t0"]] + [t + 1 for t in hits], hits):
            out.append(dict(sub=k, seg=q["seg"], action=a, **leg(log, i, lab, start, end, lay), **{f"sub_{c}": q[c] for c in COUNTS}))
    return out


def every_action(log, i):
    """No notion of a job at all: every interaction that changed something ends an action, also the ones outside standard subtasks."""
    lay, lab, start, out = M.get_layout(log.layout), M.label_steps(log, i), 0, []
    for t in np.nonzero(log.ev[:, i])[0]:
        if t // M.SEG < M.n_segments(log.T): out.append(leg(log, i, lab, start, int(t), lay))
        start = int(t) + 1
    return out


def people_rows():
    from s3.replay import load_games
    a, b = [], []
    for meta, log in load_games():
        for i in (0, 1):
            k = dict(layout=meta["layout"], trial=int(meta["trial"]), pid=int(meta["pid"][i])); a += [{**k, **r} for r in legs(log, i)]; b += [{**k, **r} for r in every_action(log, i)]
    return pd.DataFrame(a), pd.DataFrame(b)


def one_action_at_a_time(p, pools, least):
    """The ruler of 8.2 (A1) on every single action: people per 400 steps against games of 400 steps; a unit needs `least` of that action."""
    from s3.v2.validate import ruler
    from s3.v3.validate import SEED_A1
    def wide(d, unit):
        s = d.groupby([*unit, "action"])[COUNTS + ["n"]].sum(); t = add_terms(s[s.n >= least])[["m", "LM"]].rename(columns=TERMS).unstack("action")
        t.columns = [f"{c} {a}" for c, a in t.columns]; return t.reset_index()
    h = wide(p.assign(n=1), ["layout", "trial", "pid", "seg"]); h["unit"] = h.trial; cols = [f"{c} {a}" for c in ("speed", "path") for a in ALL]; out = {}
    for k, d in pools.items(): t = wide(d, ["layout", "partner", "ego", "ego_pos", "episode"]); out[k] = ruler(h, t.assign(unit=np.arange(len(t))), cols, SEED_A1).set_index(["metric", "layout"]).ratio.unstack()[list(LAYOUTS)]
    return pd.concat(out, axis=1).loc[cols], h.groupby("layout")[cols].count().T


def usable(d, key):
    n = d.groupby(key)["sub"].nunique(); return d.set_index(key).loc[n[n >= MIN_SUB].index].reset_index()


def by_ninth(d):
    """The people each S3-A partner copies: sums per map, ninth and action."""
    from s3.v3.partners import PEOPLE
    who = {(l, x["trial"], x["pid"]): k + 1 for l, v in PEOPLE.items() for k, g in enumerate(v) for x in g}
    return d.assign(ninth=[who.get(k, 0) for k in zip(d.layout, d.trial, d.pid)])


def people():
    key = ["layout", "trial", "pid"]; d, e = people_rows(); d = usable(d, key)
    print(f"{d.groupby(key).ngroups} player-games, {d.groupby(key)['sub'].nunique().sum()} jobs = {len(d)} single actions")
    s = d.groupby(key + ["sub"]); gap = max(abs(s[c].sum() - s["sub_" + c].first()).max() for c in COUNTS); print(f"1. the actions of a job added up against the job itself: largest difference in any count (L, M, T, waiting, idle) = {gap:.0f}")
    cut = add_terms(d.groupby(key)[COUNTS].sum()); job = add_terms(s[["sub_" + c for c in COUNTS]].first().groupby(level=[0, 1, 2]).sum().set_axis(COUNTS, axis=1))
    print("   speed, path, overall of each player-game, cut by action against cut by job: largest difference " + ", ".join(f"{TERMS[c]} {abs(cut[c] - job[c]).max():.1e}" for c in ("m", "LM", "LT")))
    al = add_terms(e.groupby(key)[COUNTS].sum()).reindex(cut.index); print("2. every action counted, also outside the two standard jobs: correlation with ours / mean, ours -> every action")
    for c in ("m", "LM", "LT"): print(f"   {TERMS[c]:8s} r = {np.corrcoef(cut[c], al[c])[0, 1]:.3f}   {cut[c].mean():.3f} -> {al[c].mean():.3f}   largest change {abs(cut[c] - al[c]).max():.2f}")
    print(f"   steps inside: {cut['T'].sum()} -> {al['T'].sum()}")
    n = d.assign(seg=1).groupby(key + ["action"]).size().unstack(fill_value=0)[ALL]; print("3. actions per player-game (about 1,200 steps), mean: " + ", ".join(f"{a} {n[a].mean():.1f}" for a in ALL) + "; share of player-games with fewer than 3: " + ", ".join(f"{a} {(n[a] < 3).mean():.0%}" for a in ALL))
    table("4. people per action", by_ninth(d))


def ratio(d, by):
    return add_terms(d.groupby(by)[COUNTS].sum())


def table(title, d):
    """Average over the three maps; inside a map every ninth of people weighs the same."""
    print("\n" + title); t = ratio(d, ["layout", "ninth", "action"])
    part = lambda k: t[t.index.get_level_values("ninth").isin(k)].groupby("action")[list(TERMS)].mean().loc[ALL]
    r = pd.concat({"all": part(range(1, 10)), "slow third": part((1, 2, 3))[["m", "LM"]], "fast third": part((7, 8, 9))[["m", "LM"]]}, axis=1).rename(columns=TERMS)
    r["slow/fast speed"] = r["slow third"]["speed"] / r["fast third"]["speed"]; print(r.round(2).to_string()); return t


# ------------------------------------------------------------------ the same games of S3-A and R, per action
def jobs(stage):
    from s3.v3.run import jobs as formal
    return [j for j in formal("likeness") if j["partner"][:4] in sys.argv[3:]]


def work(j):
    import zlib
    from pools import reference_pool
    from s3.rl_rollout import play_net
    from s3.v2.rank import ego
    import s3.v3.partners  # noqa: F401
    seed = zlib.crc32("|".join(str(j[k]) for k in KEY).encode()) % 2 ** 31; rows = []
    try:
        spec = reference_pool(j["layout"])[j["partner"]] if j["partner"].startswith("bias") else dict(script=j["partner"])
        for e, (log, inner) in enumerate(play_net(j["layout"], ego(j["layout"], j["ego"][:-1], int(j["ego"][-1])), spec, j["ego_pos"], j["n"], seed, slow_seed=seed)):
            d = pd.DataFrame(legs(log, 1 - j["ego_pos"]), columns=["sub", "action", *COUNTS, *[f"sub_{c}" for c in COUNTS]]); s = d.groupby("action")[COUNTS].sum().reindex(ALL, fill_value=0); n = d.groupby("action").size().reindex(ALL, fill_value=0)
            rows.append({**{k: j[k] for k in KEY}, "episode": e, "n_sub": d["sub"].nunique(), **{f"{a}|{c}": s.loc[a, c] for a in ALL for c in COUNTS}, **{f"{a}|n": n[a] for a in ALL}})
        return rows
    except Exception as e:  # noqa: BLE001
        print("JOB FAILED", [j[k] for k in KEY], repr(e), flush=True); return []


def report(csv):
    d = pd.read_csv(csv); f = pd.read_csv("results/s3a_v3_likeness_v1.csv"); f = f[f.partner.str[:4].isin(["rhy_", "bias"])]; on = [*KEY, "episode"]
    x = d.merge(f, on=on, validate="one_to_one"); assert len(x) == len(d) == len(f), (len(x), len(d), len(f))
    miss = max(abs(sum(x[f"{a}|{c}"] for a in ACTIONS[s]) - x[f"par_std_{c}_{s}"]).max() for s in "OD" for c in COUNTS); print(f"{len(d)} games; same games as the formal run, largest difference in any count = {miss:.0f}")
    long = pd.concat([d[["layout", "partner", "ego", "ego_pos", "episode", "n_sub"]].assign(action=a, **{c: d[f"{a}|{c}"] for c in COUNTS}, n=d[f"{a}|n"]) for a in ALL]); long = long[long.n_sub >= MIN_SUB]
    mine, r = long[long.partner.str.startswith("rhy")], long[long.partner.str.startswith("bias")]; mine = mine.assign(ninth=mine.partner.str[4:].astype(int))
    p = by_ninth(usable(people_rows()[0], ["layout", "trial", "pid"])); tp = table("people", p); tm = table("S3-A, version 3", mine)
    tr = ratio(r, ["layout", "action"]); print("\nR per action, average of the maps"); print(tr.groupby("action")[list(TERMS)].mean().loc[ALL].rename(columns=TERMS).round(2).to_string())
    print("\nper map, people | S3-A | R")
    for c in ("m", "LM"):
        for a in ALL: print(f"   {TERMS[c]:6s}{a:12s}" + "   ".join(f"{l} {tp[c].xs(a, level='action')[l].mean():.2f} | {tm[c].xs(a, level='action')[l].mean():.2f} | {tr[c][l, a]:.2f}" for l in LAYOUTS))
    for least in (3, 1):
        t, n = one_action_at_a_time(p, {"S3-A": mine, "R": r}, least); print(f"\none action at a time, distance / limit as in judgement A1 (<= 1 is inside); a unit needs {least} or more of that action"); print(t.round(2).to_string())
        print("   inside: " + ", ".join(f"{k} {c} {int((t[k].loc[[x for x in t.index if x.startswith(c)]] <= 1).sum().sum())}/15" for k in ("S3-A", "R") for c in ("speed", "path")) + "; people units per map, smallest cell " + str(int(n.min().min())))
    print("\nshare of the steps of the jobs spent on each action, people | S3-A | R, average of the maps")
    share = lambda t, by: (lambda s: (s / s.groupby(level=by).transform("sum")).groupby("action").mean().loc[ALL])(t["T"]); a, b, c = share(tp, [0, 1]), share(tm, [0, 1]), share(tr, [0]); print("   " + ", ".join(f"{k} {a[k]:.0%} | {b[k]:.0%} | {c[k]:.0%}" for k in ALL))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        from s3.v2 import run as V2
        V2.jobs, V2.work = jobs, work; V2.main("by_action", sys.argv[2])
    elif sys.argv[1] == "people": people()
    else: report(sys.argv[2])
