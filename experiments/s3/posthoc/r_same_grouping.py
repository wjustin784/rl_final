"""Post-hoc, report only: split the R partners the way the humans were split (lowest / highest third by L/T),
instead of mid / final, and compare path and speed again. Grouped on even-numbered units, compared on odd ones."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3.validate import agent_units
r = agent_units(pd.read_csv("results/s3a_h3b_v1.csv"))
r = r[r.partner != "normal_partner"]
r = r[~((r.layout == "random1") & (r.partner == "bias10_mid"))]      # same file as bias10_final
rng = np.random.default_rng(0)
for lay in ("random1", "random3", "unident_s"):
    g = r[r.layout == lay]
    t = lambda k: g[g.unit % 2 == k].groupby("partner")[["log_LM", "log_e", "log_m"]].mean().dropna()
    a, b = t(0), t(1); ok = a.index.intersection(b.index); a, b = a.loc[ok], b.loc[ok]
    o = a.sum(1).sort_values().index; k = len(o) // 3; w, s = o[:k], o[-k:]
    d = b.loc[w].mean() - b.loc[s].mean()
    W, S = b.loc[w].values, b.loc[s].values
    bs = W[rng.integers(0, k, (5000, k))].mean(1) - S[rng.integers(0, k, (5000, k))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    print(f"{lay}: {len(o)} partners, groups of {k}\n   weak {list(w)}\n   strong {list(s)}")
    for i, c in enumerate(("log_LM", "log_e", "log_m")):
        print(f"   {c[4:]:3s} weak/strong {np.exp(d[c]):.2f} [{np.exp(lo[i]):.2f}, {np.exp(hi[i]):.2f}]")
