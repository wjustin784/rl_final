"""Presses without effect (into a wall or counter, an interaction that does nothing): how many do people make, and what if they counted as steps of the path? Post-hoc, report only (2026-12-20).

  python -W ignore -m s3.v3.no_effect

As defined (S3_METRICS.md 3.2, fixed before any speed result): they change nothing, so they are idle steps like standing still. They lower the speed and are not part of the path.
Alternative: they count as effective steps, so they no longer lower the speed and make the path longer. Overall efficiency is the same either way.
"""
import numpy as np, pandas as pd
from s3 import metrics as M
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table
from s3.v2.validate import ruler, show
from s3.v3.partners import NAMES, PEOPLE
from s3.v3.validate import METRICS, SEED_A1

KEY = ["layout", "trial", "pid"]


def presses():
    from s3.replay import load_games
    rows, total, again, runs = [], 0, 0, []
    for meta, log in load_games():
        for i in (0, 1):
            c, a = M.label_steps(log, i)["cls"], log.act[:, i]
            wall = (a < 4) & (c == M.W_WALL); last = pd.Series(np.where(a == M.STAY, np.nan, a)).ffill().shift().to_numpy(); total += wall.sum(); again += (wall & (last == a)).sum()      # last = the press before this step, whenever it was
            runs += [len(x) for x in "".join("1" if x else " " for x in wall).split()]
            rows.append(dict(layout=meta["layout"], pressed=int((a != M.STAY).sum()), move=int(((a < 4) & (c != M.EFF)).sum()), interact=int(((a == M.INTERACT) & (c != M.EFF)).sum())))
    d = pd.DataFrame(rows); d = d[d.pressed > 0]; s = d.drop(columns="layout").sum(); share = (d.move + d.interact) / d.pressed
    print(f"1. people, whole games: {s.pressed} presses, without effect {(s.move + s.interact) / s.pressed:.1%} (moves {s.move / s.pressed:.1%}, interactions {s.interact / s.pressed:.1%}); player-games with at least one: {int((share > 0).sum())} of {len(d)}, median share {share.median():.0%}")
    print(f"   into a wall or counter: {total}; {again / total:.0%} repeat the direction of the press before; {np.mean(np.array(runs) <= 2):.0%} of the {len(runs)} runs last one or two steps")


def moved(c):
    """Take the two kinds out of idle and count them as effective steps."""
    c = c.copy(); c["M"] = c.M + c.W_wall + c.W_int; c["W_wall"] = c["W_int"] = 0; return c


def terms(c):
    t = add_terms(c); return t.assign(speed=t.m, path=t.LM, efficiency=t.LT)


def people(change):
    g = subtask_table().groupby([*KEY, "seg"]); c = g[COUNTS].sum()[g.size() >= MIN_SUB]; t = terms(change(c)).reset_index(); return t.assign(unit=t.trial)


def agents(d, change):
    d = d.sort_values(["layout", "partner", "ego_pos", "ego", "episode"], kind="stable").reset_index(drop=True)
    c = pd.DataFrame({k: d[f"par_std_{k}_O"] + d[f"par_std_{k}_D"] for k in COUNTS}).where(d.par_std_n_O + d.par_std_n_D >= MIN_SUB)
    return terms(change(c)).assign(layout=d.layout, partner=d.partner, unit=np.arange(len(d)))


def as_the_copied_person(d):
    """What if S3-A made the useless presses of the person it copies instead of standing still? The share of idle steps is taken from that person; nothing in the game changes."""
    g = subtask_table().groupby(KEY); t = g[COUNTS].sum()[g.size() >= MIN_SUB]; q = (t.W_wall + t.W_int) / (t.W_stay + t.W_wall + t.W_int); who = lambda l, p, c: PEOPLE[l][int(p[4:]) - 1][c]
    d = d.sort_values(["layout", "partner", "ego_pos", "ego", "episode"], kind="stable").reset_index(drop=True); rng = np.random.default_rng(0)
    share = np.array([q[l, x["trial"], x["pid"]] for l, x in ((l, who(l, p, c)) for l, p, c in zip(d.layout, d.partner, d.par_copied))])
    for s in "OD": k = rng.binomial(d[f"par_std_W_stay_{s}"].astype(int), share); d[f"par_std_W_stay_{s}"] -= k; d[f"par_std_W_wall_{s}"] += k
    return d


def made_of(name, c):
    free = c["T"] - c.W_pot - c.W_coll; print(f"   {name:8s} " + ", ".join(f"{n} {(c[k] / free).mean():.1%}" for k, n in (("M", "effective"), ("W_stay", "stand still"), ("W_wall", "into a wall or counter"), ("W_int", "useless interaction"))))


if __name__ == "__main__":
    presses(); same = lambda c: c; d = pd.read_csv("results/s3a_v3_likeness_v1.csv"); pools = {"S3-A v3": d[d.partner.isin(NAMES)], "R": d[d.partner.str.startswith("bias")]}
    print("\n2. steps without waiting inside standard subtasks, average of the maps"); made_of("people", subtask_table().groupby("layout")[COUNTS].sum())
    for k, p in pools.items(): made_of(k, pd.DataFrame({c: (p[f"par_std_{c}_O"] + p[f"par_std_{c}_D"]).groupby(p.layout).sum() for c in COUNTS}))
    for title, change in (("as defined: presses without effect are idle", same), ("alternative: presses without effect count as steps of the path", moved)):
        h = people(change); print(f"\n3. {title}"); t = {k: agents(p, change) for k, p in pools.items()}
        print("   raw means, random1 random3 unident_s: " + "; ".join(f"{c} people " + " ".join(f"{h[h.layout == l][c].mean():.2f}" for l in LAYOUTS) + "".join(f" | {k} " + " ".join(f"{x[x.layout == l][c].mean():.2f}" for l in LAYOUTS) for k, x in t.items()) for c in METRICS))
        for k, x in t.items(): r = ruler(h, x, METRICS, SEED_A1); show(f"   {k}, distance / limit as in A1: {r.ok.sum()}/9", r)
    r = ruler(people(moved), agents(as_the_copied_person(pools["S3-A v3"]), moved), METRICS, SEED_A1); show(f"4. alternative, if S3-A also pressed without effect as often as the person it copies: {r.ok.sum()}/9", r)
