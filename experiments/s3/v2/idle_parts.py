"""What are the idle steps made of, and does the figure change if only standing still counts as idle? (post-hoc, report only)

  python -W ignore -m s3.v2.idle_parts

Idle (the part that lowers the speed number) = steps that change nothing and are not waiting for the pot or the teammate:
standing still, pressing a direction that is already faced and blocked by a wall or counter, and an interaction without effect.
Trained agents never do the second kind: the environment masks it (Overcooked_Env._get_available_actions).
The weak and strong groups are those of fig_source.py under every definition.
"""
import numpy as np, pandas as pd
from s3.h3a import COUNTS, LAYOUTS, subtask_table, unit_table
from s3.validate import agent_units
W, NAMES = ["W_stay", "W_wall", "W_int"], ("stand still", "push against wall / counter", "interact, no effect")
TERMS = ["log_m", "log_LM", "log_e"]


def parts(name, d):
    c = d.groupby("layout")[COUNTS].sum(); s = c[W].div(c[W].sum(axis=1), axis=0); free = c["T"] - c.W_pot - c.W_coll
    print(f"   {name:10s}" + "  ".join(f"{n} {s[k].mean():.1%} (" + " ".join(f"{v:.0%}" for v in s[k]) + ")" for k, n in zip(W, NAMES)) + f"   idle share of the steps without waiting {(c[W].sum(axis=1) / free).mean():.0%}")


def both_sides(d):
    return pd.DataFrame({k: sum(d[f"par_std_{k}_{x}"] for x in "OD") for k in COUNTS}).assign(layout=d.layout)


def move(d, to, pre="", post=("",)):
    """Take the last two kinds out of idle: count them as effective steps ("M"), or take them out of the subtask ("drop")."""
    d = d.copy()
    for x in post:
        k = d[f"{pre}W_wall{x}"] + d[f"{pre}W_int{x}"]
        if to == "M": d[f"{pre}M{x}"] += k
        if to == "drop": d[f"{pre}T{x}"] -= k
        if to: d[f"{pre}W_wall{x}"] = 0; d[f"{pre}W_int{x}"] = 0
    return d


def human_units(d):
    u = unit_table(d).set_index(["layout", "trial", "pid"]); return u, u.group_LT


def r_units(d):
    u = agent_units(d); half = lambda k: u[u.unit % 2 == k].groupby(["layout", "partner"])[TERMS].mean().dropna()
    a, b = half(0), half(1); ok = a.index.intersection(b.index); return b.loc[ok], a.loc[ok].sum(axis=1)


def thirds(rank):
    out = {}
    for l in LAYOUTS:
        i = rank[rank.index.get_level_values(0) == l].sort_values(kind="stable").index; k = len(i) // 3; out[l] = (i[:k], i[-k:])
    return out


def gap(u, g, cols):
    return pd.concat([u.loc[g[l][0], cols].mean() - u.loc[g[l][1], cols].mean() for l in LAYOUTS], axis=1).mean(axis=1)


sub = subtask_table(); csv = pd.read_csv("results/s3a_h3b_v1.csv"); csv = csv[csv.partner != "normal_partner"]
csv = csv[~((csv.layout == "random1") & (csv.partner == "bias10_mid"))]                       # the same file as bias10_final
s3 = pd.read_csv("results/s3a_v2_likeness_v1.csv"); s3 = s3[s3.partner.str.startswith("near_")]
print("=== what idle steps are made of (average of the three maps, each map in brackets)")
parts("humans", sub); parts("R", both_sides(csv)); parts("S3-A v2", both_sides(s3))

hu, hr = human_units(sub); ru, rr = r_units(csv); G = {"human": thirds(hr), "R": thirds(rr)}
idle = ["idle_stay", "idle_wall", "idle_int"]; mean = lambda j: pd.concat([hu.loc[G["human"][l][j], idle].mean() for l in LAYOUTS], axis=1).mean(axis=1)
w, s = mean(0), mean(1); extra = w - s
print("\n=== weak and strong humans: idle steps as a share of the steps without waiting")
for k, n in zip(idle, NAMES): print(f"   {n:28s} weak {w[k]:.1%}  strong {s[k]:.1%}  share of the extra idling {extra[k] / extra.sum():.0%}")

print("\n=== weak / strong under three definitions of idle (rest = the term that the two moved kinds form when they stand alone)")
whole = {"human": gap(hu, G["human"], TERMS).sum(), "R": gap(ru, G["R"], TERMS).sum()}
for name, to in (("as defined: all three kinds are idle", None), ("only standing still is idle, the other two kinds stand alone", "drop"), ("only standing still is idle, the other two kinds count as effective steps", "M")):
    print("  " + name)
    for who, u in (("human", human_units(move(sub, to))[0]), ("R", r_units(move(csv, to, "par_std_", ("_O", "_D")))[0])):
        g = gap(u, G[who], TERMS); t = whole[who]; rest = t - g.sum()
        print(f"     {who:6s} speed {np.exp(g.log_m):.3f}  path {np.exp(g.log_LM):.3f}  waiting {np.exp(g.log_e):.3f}  rest {np.exp(rest):.3f}   share of the gap: "
              f"speed {g.log_m / t:.0%}, path {g.log_LM / t:.0%}, waiting {g.log_e / t:.0%}, rest {rest / t:.0%}")
