"""Pilot, report only: does version 2 also fit humans that were not used to set its speeds?

Split the 19 pairs at random many times. Ten pairs set the nine speeds (ninths of their speed distribution, capped at 1);
the other nine pairs are compared with that pool and with R. Agent games are the pilot's: the partner with the nearest p,
rescaled to the new p (speed follows p almost exactly, see the script pilot).
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table
from s3.v2.compare import pools, thirds
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
CSV = sys.argv[2] if len(sys.argv) > 2 else "results/s3a_v2_pilot_rl_near.csv"
rng = np.random.default_rng(0)
sub = subtask_table(); key = ["layout", "trial", "pair", "pid"]
g = sub.groupby(key); m = add_terms(g[COUNTS].sum()).m[g.size() >= MIN_SUB].rename("m_all").reset_index()
u = unit_table(sub).merge(m, on=key); pairs = sorted(u.pair.unique()); by = {p: u[u.pair == p] for p in pairs}
P = pools(CSV); R, V1, V2 = P["R (20)"], P["S3 v1 (6)"], P["S3 v2 (9)"]
have = {n: int(n.split("_")[1]) / 1000 for n in V2.partner.unique() if not n.endswith("b")}
unit = {l: {n: V2[(V2.layout == l) & (V2.partner == n)].speed.values / V2[(V2.layout == l) & (V2.partner == n)].speed.mean() for n in have} for l in LAYOUTS}
fixed = {n: {l: d[d.layout == l].speed.values for l in LAYOUTS} for n, d in (("R", R), ("S3 v1", V1))}
Rt = {l: [t.speed.values for t in thirds(R[R.layout == l])] for l in LAYOUTS}


def speeds(x):
    """Nine p: the ninths of the speed distribution of these humans, averaged over maps, capped at 1."""
    q = []
    for l in LAYOUTS:
        s = x[x.layout == l].sort_values("group_LT", kind="stable"); k = len(s) // 3
        q.append(np.quantile(s.m_all / np.exp(np.log(s.m_all.tail(k)).mean()), (np.arange(9) + .5) / 9))
    return np.minimum(np.mean(q, 0), 1)


rows = []
for _ in range(N):
    o = rng.permutation(len(pairs)); a, b = (pd.concat([by[pairs[i]] for i in s]) for s in (o[:10], o[10:]))
    p = speeds(a); rec = {}
    for l in LAYOUTS:
        s = b[b.layout == l].sort_values("group_LT", kind="stable"); k = len(s) // 3
        h = np.exp(s.log_m - s.log_m.tail(k).mean()).values
        new = [unit[l][min(have, key=lambda n: abs(have[n] - x))] * x for x in p]
        rec[("everyone", "S3 v2", l)], rec[("slow third", "S3 v2", l)] = W(h, np.concatenate(new)), W(h[:k], np.concatenate(new[:3]))
        for n, f in fixed.items():
            rec[("everyone", n, l)] = W(h, f[l])
        rec[("slow third", "R", l)] = W(h[:k], Rt[l][0])                 # R's own slowest third, the kindest choice for R
        rec[("slow third", "S3 v1", l)] = W(h[:k], fixed["S3 v1"][l])
    rows.append({**rec, "lo": p[0], "mid": p[4], "hi": p[8]})
d = pd.DataFrame(rows)
print(f"{N} splits; slowest / middle / fastest p set from ten pairs: " + "  ".join(f"{d[c].median():.2f} [{d[c].quantile(.025):.2f}, {d[c].quantile(.975):.2f}]" for c in ("lo", "mid", "hi")))
for who in ("everyone", "slow third"):
    av = {n: d[[(who, n, l) for l in LAYOUTS]].mean(1) for n in ("R", "S3 v1", "S3 v2")}
    print(f"\ndistance to {who} of the other nine pairs, average over maps, median over splits: " + "  ".join(f"{n} {v.median():.3f}" for n, v in av.items()))
    print("   version 2 closer than R in " + "  ".join(f"{l} {(d[(who, 'S3 v2', l)] < d[(who, 'R', l)]).mean():.0%}" for l in LAYOUTS) + f"  average {(av['S3 v2'] < av['R']).mean():.0%}   | closer than version 1 in {(av['S3 v2'] < av['S3 v1']).mean():.0%}")
