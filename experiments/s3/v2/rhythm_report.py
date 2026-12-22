"""EXPLORATORY: how much closer to people do the partners of s3/v2/rhythm.py get than version 2? (report only, writes nothing)

  python -W ignore -m s3.v2.rhythm_report results/s3a_closer_pilot_v1.csv

All partners next to the same egos (six methods, checkpoints 1-2, both seats, two games). Distances and limits are those of judgement A
(s3/v2/validate.py): distance to people / 95th percentile between two random halves of people, 400-step units, <= 1 is inside.
Three ways to line up agents with people, because raw speeds and multiples answer different questions:
  raw      no lining up: the numbers as they are
  p = 1    judgement A: the full-speed script stands for the strong third of people (no such partner in rhy_)
  own      everybody is divided by his own strong / fast third
"""
import sys
import numpy as np, pandas as pd
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms
from s3.v2 import validate as V
from s3.v2.pool import names as v2_names
from s3.v2.return_dist import above, load, overlap

PILOT = "results/s3a_v2_pilot_rl_near.csv"


def units(d):
    s = pd.DataFrame({k: d[f"par_std_{k}_O"] + d[f"par_std_{k}_D"] for k in COUNTS}); n = d.par_std_n_O + d.par_std_n_D
    return add_terms(s.where(n >= MIN_SUB))[["m", "LM", "LT"]].assign(layout=d.layout.values, partner=d.partner.values, unit=np.arange(len(d)))


def lined(t, how, fast, plain=None):
    """speed, path and efficiency columns under one way of lining up."""
    if how == "raw": return V.add_metrics(t, {l: (1.0, 1.0) for l in LAYOUTS})
    b = t[t.partner.isin(fast if how == "own" else [plain])].groupby("layout")[["m", "LT"]].mean(); return V.add_metrics(t, {l: (b.m[l], b.LT[l]) for l in LAYOUTS})


if __name__ == "__main__":
    new = pd.read_csv(sys.argv[1]); old = pd.read_csv(PILOT); full = old[old.partner == "near_1000"]; nine = v2_names(); r9 = [f"rhy_{k}" for k in range(1, 10)]; p9 = [n.replace("near", "pau") if n != "near_1000" else n for n in nine]
    assert set(new.ego) == set(old.ego) and (new.groupby(["layout", "partner", "ego", "ego_pos"]).size() == 2).all() and new.partner.nunique() == 16 and len(new) == 16 * 3 * 12 * 2 * 2, "the pilot is not complete"
    D = {"version 2": (old, nine), "long stops": (pd.concat([new[new.partner.str.startswith("pau")], full], ignore_index=True), p9), "rhythm of people": (new[new.partner.str.startswith("rhy")].reset_index(drop=True), r9)}
    print(f"{len(new)} games; script errors {int(new.par_failed.sum())}")
    seg, game = V.human_table(); hraw = V.add_metrics(seg[["m", "LM", "LT", "layout", "trial", "unit", "third"]], {l: (1.0, 1.0) for l in LAYOUTS})
    U = {k: units(d.reset_index(drop=True)) for k, (d, _) in D.items()}
    for how in ("p = 1", "own", "raw"):
        for k, (d, nm) in D.items():
            if how == "p = 1" and k == "rhythm of people": continue
            t = lined(U[k], how, nm[6:], "near_1000"); r = V.ruler(hraw if how == "raw" else seg, V.pick(t, nm)); V.show(f"{k}, lined up: {how}  ({int(r.ok.sum())}/9 inside)", r)
    print("\nweak / strong: slow three against fast three partners, people by thirds (means of logs, three maps and average)")
    u = game; H = {c: [np.log(u[(u.layout == l) & (u.third == 0)][c]).mean() - np.log(u[(u.layout == l) & (u.third == 2)][c]).mean() for l in LAYOUTS] for c in ("m", "LM", "LT")}
    line = lambda v: " ".join(f"{np.exp(x):.2f}" for x in v) + f" | {np.exp(np.mean(v)):.2f}"
    for c, name in (("m", "speed"), ("LM", "path"), ("LT", "efficiency")):
        print(f"  {name:10} people {line(H[c])}")
        for k, (d, nm) in D.items():
            t = U[k]; f = lambda l, p: np.log(V.pick(t[t.layout == l], p)[c].dropna()).mean(); print(f"  {'':10} {k:17}{line([f(l, nm[:3]) - f(l, nm[6:]) for l in LAYOUTS])}")
    print("\nraw speed of the nine partners: " + "; ".join(f"{k}: " + " ".join(f"{U[k][U[k].partner == p].m.mean():.2f}" for p in nm) for k, (d, nm) in D.items()))
    print("\nshare of the inserted standing still that lies in stops of 5+ steps (people: 27% of the weak, 12% of the strong; 49% of what the weak have more)")
    for k, (d, nm) in D.items():
        q = d.groupby("partner")[["par_ins_in_pause", "par_ins_judged_O", "par_ins_judged_D"]].sum(); q = q.par_ins_in_pause / (q.par_ins_judged_O + q.par_ins_judged_D); print(f"  {k:17}" + " ".join(f"{p} {q[p]:.0%}" for p in dict.fromkeys(nm) if p != "near_1000"))
    print("\nsame egos, score: mean over methods, and against the human proxy S5 (ratio of scores, overlap of the distributions)")
    a = load(); a = a[a.ego_seed.isin((1, 2)) & a.method.isin({e[:-1] for e in new.ego})]
    S = {p: a[a.pool == p] for p in ("S5", "S5 new", "R")}
    for k, (d, nm) in D.items(): S[k] = V.pick(d.assign(method=d.ego.str[:-1])[["layout", "partner", "method", "reward"]], nm)
    S["rhythm, slow three"] = S["rhythm of people"][S["rhythm of people"].partner.isin(r9[:3])]
    M = sorted(set(a.method)); mean = lambda p, l: np.mean([S[p][(S[p].layout == l) & (S[p].method == m)].reward.mean() for m in M])
    for p in S:
        row = [f"{p:19}"]
        for l in LAYOUTS:
            g = lambda q, m: S[q][(S[q].layout == l) & (S[q].method == m)].reward.to_numpy()
            row.append(f"{l} {mean(p, l):4.0f}" + ("" if p.startswith("S5") else " (" + ", ".join(f"{np.mean([g(p, m).mean() / g(s, m).mean() for m in M]):.2f}x {np.mean([overlap(g(p, m), g(s, m)) for m in M]):.0%}" for s in ("S5", "S5 new")) + ")"))
        print("  " + "   ".join(row))
