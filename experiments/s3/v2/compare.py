"""Pilot, report only: humans, R, S3 version 1 and S3 version 2 on one ruler.

  python -W ignore -m s3.v2.compare [results/s3a_v2_pilot_rl.csv | results/s3a_v2_pilot_rl_near.csv]

All pools play next to the same companions: six methods, seeds 1-2 (one or two games per partner, companion and seat).
Speed = m as a multiple of a fast reference (strong third of humans; the same pool's partner that never waits, p = 1,
next to the same kind of companion). Path = L/M, raw level. Same definitions as s3/posthoc/heldout_closer.py and s2_ruler.py.
Humans are cut into thirds by L/T on odd subtasks and measured on even ones; partners are cut into thirds by their speed.
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W
from human_likeness import dist_to_human, noise_ceiling
from s3.games import SUMS
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table

V1 = [f"slow_{k}_s{i}" for k in ("onion", "both") for i in (1, 2, 3)]


def units(d, normal, names=None, size=3):
    """One row per `size` games of the same partner on the same map and seat: speed multiple and path level."""
    d = d.sort_values(["layout", "partner", "ego_pos", "episode", "ego"], kind="stable").reset_index(drop=True)
    d["unit"] = d.groupby(["layout", "partner", "ego_pos"]).cumcount() // size
    g = d.groupby(["layout", "partner", "ego_pos", "unit"]).sum(numeric_only=True)
    c = pd.DataFrame({k: g[f"par_std_{k}_O"] + g[f"par_std_{k}_D"] for k in COUNTS})
    t = add_terms(c.where(g.par_std_n_O + g.par_std_n_D >= MIN_SUB)).reset_index()
    ref = np.exp(t[t.partner == normal].groupby("layout").log_m.mean())
    t["speed"], t["path"] = t.m / t.layout.map(ref), t.LM
    return (t if names is None else t[t.partner.isin(names)]).dropna(subset=["speed"])[["layout", "partner", "speed", "path"]]


def pools(v2_csv, size=3):
    """All pools next to the same companions (six methods, seeds 1-2). The reference of R and of version 1 is the plain script."""
    from s3.v2.pilot import SPEEDS
    from s3.v2.partners import name_of
    old = pd.concat([pd.read_csv("results/s3a_v2_pilot_rl_refs.csv"), pd.read_csv("results/s3a_v2_pilot_rl.csv").query("partner == 'raw_1000'")])
    old = units(old, "raw_1000", size=size)
    base = "near" if "near" in v2_csv else "v2"
    v2 = units(pd.read_csv(v2_csv), f"{base}_1000", [name_of(p, base) for p in SPEEDS], size=size)
    twice = v2[v2.partner == f"{base}_1000"].assign(partner=f"{base}_1000b")      # two of the nine partners have p = 1
    return {"R (20)": old[old.partner.str.startswith("bias")], "S3 v1 (6)": old[old.partner.isin(V1)], "S3 v2 (9)": pd.concat([v2, twice]),
            "plain script": old[old.partner == "raw_1000"]}


def thirds(d):
    """Cut the partners of one map into slow / middle / fast by their mean speed."""
    s = d.groupby("partner").speed.mean().sort_values(); k = len(s) // 3
    return [d[d.partner.isin(s.index[:k])], d[d.partner.isin(s.index[k:-k])], d[d.partner.isin(s.index[-k:])]]


def humans():
    """Player x game, even subtasks; third 0 / 1 / 2 = slow / middle / fast by L/T on the odd ones."""
    out = []
    u = unit_table(subtask_table())
    for l in LAYOUTS:
        x = u[u.layout == l].sort_values("group_LT", kind="stable"); k = len(x) // 3
        x = x.assign(third=np.r_[np.zeros(k), np.ones(len(x) - 2 * k), np.full(k, 2)], path=np.exp(x.log_LM))
        out.append(x.assign(speed=np.exp(x.log_m - x.log_m.tail(k).mean()), unit=x.trial))
    return pd.concat(out)


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "results/s3a_v2_pilot_rl.csv"
    H, P = humans(), pools(csv)
    geo = lambda x: np.exp(np.log(x).mean())
    print("[mean speed of the slow / middle / fast third, per map and averaged]")
    rows = [("humans", [[geo(H[(H.layout == l) & (H.third == k)].speed) for k in range(3)] for l in LAYOUTS])]
    script = P.pop("plain script")
    rows += [(n, [[geo(t.speed) for t in thirds(p[p.layout == l])] for l in LAYOUTS]) for n, p in P.items()]
    for n, v in rows:
        print(f"  {n:12s}" + " | ".join(f"{l} " + " ".join(f"{x:.2f}" for x in r) for l, r in zip(LAYOUTS, v)) + " | average " + " ".join(f"{x:.2f}" for x in np.exp(np.log(np.array(v)).mean(0))))
    print("\n[mean path level L/M]   humans: slow / middle / fast third; pools: all partners")
    print("  humans      " + " | ".join(f"{l} " + " ".join(f"{geo(H[(H.layout == l) & (H.third == k)].path):.2f}" for k in range(3)) for l in LAYOUTS))
    for n, p in [*P.items(), ("plain script", script)]:
        print(f"  {n:12s}" + " | ".join(f"{l} {geo(p[p.layout == l].path):.2f}" for l in LAYOUTS) + f" | partners measured {[p[p.layout == l].partner.nunique() for l in LAYOUTS]}")
    print("\n[distance to everyone, Wasserstein; smaller = closer]            speed: per map, average | path: per map, average")
    for n, p in P.items():
        line = []
        for c in ("speed", "path"):
            d = [W(H[H.layout == l][c], p[p.layout == l][c]) for l in LAYOUTS]; line.append(" ".join(f"{x:.3f}" for x in d + [np.mean(d)]))
        print(f"  {n:12s}" + " | ".join(line))
    print("\n[S2's ruler: distance / 95th percentile of the distance between two halves of the humans; <= 1 passes]")
    rng = np.random.default_rng(0)
    for title, pick in (("everyone", None), ("slow third", 0), ("middle third", 1), ("fast third", 2)):
        h = H if pick is None else H[H.third == pick]
        for c in ("speed", "path") if pick is None else ("speed",):
            ceil = noise_ceiling(h, c, rng)
            for n, p in P.items():
                q = p if pick is None else pd.concat([thirds(p[p.layout == l])[pick] for l in LAYOUTS])
                r = [dist_to_human(h[h.layout == l], q[q.layout == l].assign(unit=range((q.layout == l).sum())), c, ceil[l][2], rng) / ceil[l][1] for l in LAYOUTS]
                print(f"  {title:13s}{c:6s} {n:12s}" + "  ".join(f"{l} {x:5.2f}" for l, x in zip(LAYOUTS, r)) + f"   passes {sum(x <= 1 for x in r)}/3")
