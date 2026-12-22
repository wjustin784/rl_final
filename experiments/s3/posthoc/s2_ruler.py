"""Post-hoc, report only: the S2 human-likeness test (human_likeness.py, same functions) applied to the S3 terms.

Unit: one player in one 400-step segment, as in S2. ratio = distance to humans / 95th percentile of the distance between
two random halves of the humans; ratio <= 1 counts as "within human noise".
  speed  m as a multiple of a fast reference on the same map (strong third of humans; normal partner with the same ego)
  path   L/M, raw level
S3 was tuned on these humans, so this shows where the pools lie; it is not an independent validation.
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from human_likeness import dist_to_human, noise_ceiling
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table
B_SLOW = ["slow_onion_s1", "slow_onion_s2", "slow_onion_s3", "slow_both_s1", "slow_both_s2", "slow_both_s3"]
rng = np.random.default_rng(0)

sub = subtask_table(); key = ["layout", "trial", "pid"]
u = unit_table(sub)
g = sub.groupby(key + ["seg"]); h = add_terms(g[COUNTS].sum())[["m", "LM"]][g.size() >= MIN_SUB].reset_index()
whole = add_terms(sub.groupby(key)[COUNTS].sum()).m
ref, weak = {}, set()
for lay in LAYOUTS:
    x = u[u.layout == lay].sort_values("group_LT", kind="stable"); k = len(x) // 3
    ref[lay] = np.exp(np.mean([np.log(whole[(lay, r.trial, r.pid)]) for r in x.tail(k).itertuples()]))
    weak |= {(lay, r.trial, r.pid) for r in x.head(k).itertuples()}
h["speed"] = h.m / h.layout.map(ref); h["path"] = h.LM; h["unit"] = h.trial
h["weak"] = [t in weak for t in zip(h.layout, h.trial, h.pid)]


def episodes(csv, ego=None):
    d = pd.read_csv(csv); d = d if ego is None else d[d.ego == ego]
    c = pd.DataFrame({k: d[f"par_std_{k}_O"] + d[f"par_std_{k}_D"] for k in COUNTS})
    t = add_terms(c.where(d.par_std_n_O + d.par_std_n_D >= MIN_SUB))
    d = d[["layout", "partner"]].assign(path=t.LM, raw=t.m); n = d[d.partner == "normal_partner"].groupby("layout").raw.mean()
    return d.assign(speed=d.raw / d.layout.map(n), unit=np.arange(len(d)))


R, S = episodes("results/s3a_h3b_v1.csv"), episodes("results/s3a_h3c_v1.csv", "normal_partner")
pools = {"R (20 partners)": R[R.partner != "normal_partner"], "S3 slow (6 partners)": S[S.partner.isin(B_SLOW)],
         "S3 slow_both only": S[S.partner.str.startswith("slow_both")], "normal partner": S[S.partner == "normal_partner"]}


def mix(a, b, share, n=3000):
    """Per map: a share of rows from b, the rest from a (rows with both terms)."""
    out = []
    for lay in LAYOUTS:
        x, y = (d[(d.layout == lay) & d.speed.notna() & d.path.notna()] for d in (a, b))
        k = int(n * share); out += [x.iloc[rng.integers(0, len(x), n - k)], y.iloc[rng.integers(0, len(y), k)]]
    return pd.concat(out).assign(unit=lambda d: np.arange(len(d)))


pools["2/3 R + 1/3 S3 slow"] = mix(pools["R (20 partners)"], pools["S3 slow (6 partners)"], 1 / 3)
for title, hh in (("all humans", h), ("weak third of humans only", h[h.weak])):
    print(f"\n=== distance to {title} / human noise ceiling (<= 1 passes)")
    for metric in ("speed", "path"):
        c = noise_ceiling(hh, metric, rng)
        print(f"[{metric}]  human mean " + "  ".join(f"{l} {hh[hh.layout == l][metric].mean():.2f}" for l in LAYOUTS) + "   ceiling p95 " + "  ".join(f"{c[l][1]:.3f}" for l in LAYOUTS))
        for name, p in pools.items():
            r = [dist_to_human(hh[hh.layout == l], p[p.layout == l], metric, c[l][2], rng) / c[l][1] for l in LAYOUTS]
            print(f"   {name:22s} ratio " + "  ".join(f"{l} {x:5.2f}" for l, x in zip(LAYOUTS, r)) + f"   passes {sum(x <= 1 for x in r)}/3   | mean " + "  ".join(f"{p[p.layout == l][metric].mean():.2f}" for l in LAYOUTS))
