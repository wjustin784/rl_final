"""Judgement A of S3-A version 2: does the pool look like people? (S3_METRICS.md 7.2)

  python -W ignore -m s3.v2.validate results/s3a_v2_likeness_v1.csv

Judged: 3 metrics x 3 maps, unit 400 steps, distance / human noise ceiling <= 1 in all nine cells, with S2's functions.
Everything else that is printed is report only.
"""
import json, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
from human_likeness import dist_to_human, noise_ceiling      # S2's own code
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table
from s3.v2.pool import PARTS, names

OUT = Path("results/analysis/s3a_v2")
SEED = zlib.crc32(b"S3-v2-likeness-v1")
METRICS = {"speed": "m", "path": "LM", "efficiency": "LT"}
PLAIN = "raw_1000"                                            # = normal_partner, the reference of R


def thirds_of(u):
    """Per map: the player-games with the lowest, middle and highest L/T on the odd subtasks (4.1)."""
    out = {}
    for l in LAYOUTS:
        x = u[u.layout == l].sort_values("group_LT", kind="stable"); k = len(x) // 3
        out[l] = [x.head(k), x.iloc[k:len(x) - k], x.tail(k)]
    return out


def add_metrics(t, ref):
    """speed and efficiency as multiples of the map's reference {map: (m, L/T)}; path as it is."""
    return t.assign(speed=t.m / t.layout.map(lambda l: ref[l][0]), path=t.LM, efficiency=t.LT / t.layout.map(lambda l: ref[l][1]))


def human_table():
    """(one row per player and 400-step segment, one row per player-game from the even subtasks)"""
    sub = subtask_table(); u = unit_table(sub); parts = thirds_of(u)
    ref = {l: tuple(np.exp(parts[l][2][c].mean()) for c in ("log_m", "log_LT")) for l in LAYOUTS}
    g = sub.groupby(["layout", "trial", "pid", "seg"])
    seg = add_terms(g[COUNTS].sum())[g.size() >= MIN_SUB].reset_index()
    third = {(l, r.trial, r.pid): k for l in LAYOUTS for k in range(3) for r in parts[l][k].itertuples()}
    game = u.assign(m=np.exp(u.log_m), LM=np.exp(u.log_LM), LT=np.exp(u.log_LT))
    seg, game = (add_metrics(t, ref).assign(unit=t.trial, third=[third.get(x) for x in zip(t.layout, t.trial, t.pid)]) for t in (seg, game))
    return seg, game


def agent_table(d, normal, size=1):
    """One row per `size` games of one partner on one map and seat."""
    d = d.sort_values(["layout", "partner", "ego_pos", "episode", "ego"], kind="stable").reset_index(drop=True)
    d["unit"] = d.groupby(["layout", "partner", "ego_pos"]).cumcount() // size
    g = d.groupby(["layout", "partner", "ego_pos", "unit"]).sum(numeric_only=True)
    sums = pd.DataFrame({k: g[f"par_std_{k}_O"] + g[f"par_std_{k}_D"] for k in COUNTS})
    t = add_terms(sums.where(g.par_std_n_O + g.par_std_n_D >= MIN_SUB))
    for x in "OD":
        s = add_terms(pd.DataFrame({k: g[f"par_std_{k}_{x}"] for k in COUNTS}).where(g[f"par_std_n_{x}"] >= MIN_SUB)); t["m_" + x] = s.m
    t = t.reset_index(); b = t[t.partner == normal].groupby("layout")[["m", "LT", "m_O", "m_D"]].mean()
    t = add_metrics(t, {l: (b.m[l], b.LT[l]) for l in LAYOUTS})
    for x in "OD":
        t["speed_" + x] = t["m_" + x] / t.layout.map(b["m_" + x])
    return t.assign(unit=np.arange(len(t)))


def pick(t, partners):
    """Rows of these partners; a name that appears twice counts twice."""
    return pd.concat([t[t.partner == p] for p in partners]).assign(unit=lambda x: np.arange(len(x)))


def ruler(h, pool, metrics=METRICS, seed=SEED):
    rng, rows = np.random.default_rng(seed), []
    for c in metrics:
        top = noise_ceiling(h, c, rng)
        for l in LAYOUTS:
            d = dist_to_human(h[h.layout == l], pool[pool.layout == l], c, top[l][2], rng)
            rows.append(dict(metric=c, layout=l, distance=d, ceiling=top[l][1], ratio=d / top[l][1], ok=bool(d / top[l][1] <= 1)))
    return pd.DataFrame(rows)


def show(title, r):
    w = r.pivot(index="metric", columns="layout", values="ratio").loc[list(dict.fromkeys(r.metric))]
    print(f"\n{title}"); print(w.round(2).assign(passes=r.groupby("metric").ok.sum().astype(str) + "/3").to_string())


def main(csv):
    from s3.v2.run import METHODS, SEEDS
    d = pd.read_csv(csv); own, nine = list(dict.fromkeys(names())), names()
    cells = d[d.partner.isin(own)].groupby(["layout", "partner", "ego", "ego_pos"]).size()
    assert len(cells) == 3 * 8 * 12 * 2 and (cells == 4).all(), "the run is not complete"
    assert set(d.ego) == {f"{m}{s}" for m in METHODS for s in SEEDS}
    seg, game = human_table(); OUT.mkdir(parents=True, exist_ok=True)
    mine, r = d[d.partner.isin(own)], d[d.partner.str.startswith("bias") | (d.partner == PLAIN)]
    v2, bias = agent_table(mine, own[-1]), agent_table(r, PLAIN); bias = bias[bias.partner != PLAIN]

    j = ruler(seg, pick(v2, nine)); verdict = bool(j.ok.all())
    show("=== JUDGED: S3 version 2 against all humans, 400-step units (ratio <= 1 passes)", j)
    print(f"cells passed: {j.ok.sum()}/9   ->  judgement A: {'PASS' if verdict else 'NOT PASSED'}")
    print(f"partner script errors: {int(mine.par_failed.sum())} of {int(mine.par_acted.sum())} steps")
    j.to_csv(OUT / "likeness_judged.csv", index=False)
    (OUT / "likeness.json").write_text(json.dumps(dict(cells_passed=int(j.ok.sum()), judgement_A=verdict, source=csv), indent=1) + "\n")

    print("\n######## report only")
    rr = ruler(seg, bias.assign(unit=np.arange(len(bias)))); show("R, same nine cells", rr); print(f"cells passed: {rr.ok.sum()}/9")
    show("version 2 with whole games as units (the pilot's way)", ruler(game, pick(agent_table(mine, own[-1], 3), nine)))
    more = [rr.assign(what="R, 400 steps")]
    for part, k in (("slow", 0), ("middle", 1), ("fast", 2)):
        for who, p in (("v2", pick(v2, nine[slice(*PARTS[part])])),):
            x = ruler(seg[seg.third == k], p); show(f"{who}, {part} third against the {part} third of humans", x); more.append(x.assign(what=f"v2 {part} third"))
    print("\nratios with ten other seeds, min-max: " + "; ".join(f"{c} {l} {g.ratio.min():.2f}-{g.ratio.max():.2f}" for (c, l), g in pd.concat([ruler(seg, pick(v2, nine), seed=s) for s in range(10)]).groupby(["metric", "layout"], sort=False)))

    geo = lambda x: np.exp(np.log(x.dropna()).mean())
    print("\nmean of each third, per map and averaged (humans: player-games, even subtasks)")
    g3 = agent_table(mine, own[-1], 3); ug = unit_table(subtask_table()); tu = thirds_of(ug)
    ranked = {l: bias[bias.layout == l].groupby("partner").speed.mean().dropna().sort_values().index for l in LAYOUTS}
    for c in METRICS:
        for who in ("humans", "v2", "R"):
            t = np.array([[geo(game[(game.layout == l) & (game.third == k)][c]) if who == "humans" else
                           geo(pick(v2[v2.layout == l], nine[slice(*PARTS[p])])[c]) if who == "v2" else
                           geo(bias[(bias.layout == l) & bias.partner.isin(np.array_split(ranked[l], 3)[k])][c]) for k, p in enumerate(PARTS)] for l in LAYOUTS])
            print(f"   {c:10s} {who:7s}" + " | ".join(f"{l} " + " ".join(f"{x:.2f}" for x in r_) for l, r_ in zip(LAYOUTS, t)) + " | average " + " ".join(f"{x:.2f}" for x in np.exp(np.log(t).mean(0))))
    for x in "OD":
        t = np.array([[np.exp(tu[l][k]["log_m_" + x].mean() - tu[l][2]["log_m_" + x].mean()) for k in range(3)] for l in LAYOUTS])
        s = np.array([[geo(pick(g3[g3.layout == l], nine[slice(*PARTS[p])])["speed_" + x]) for p in PARTS] for l in LAYOUTS])
        for who, v in (("humans", t), ("v2", s)):
            print(f"   speed, side {x} {who:7s}" + " | ".join(f"{l} " + " ".join(f"{y:.2f}" for y in r_) for l, r_ in zip(LAYOUTS, v)) + " | average " + " ".join(f"{y:.2f}" for y in np.exp(np.log(v).mean(0))))
    q = mine.groupby("partner").sum(numeric_only=True); q = (q.par_ins_in_pause / (q.par_ins_judged_O + q.par_ins_judged_D))
    print("\nshare of inserted waiting in pauses of 5+ steps:", {p: round(float(q[p]), 2) for p in own[:-1]}, "(extra waiting of slow humans: 0.49)")
    pd.concat(more).to_csv(OUT / "likeness_report.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
