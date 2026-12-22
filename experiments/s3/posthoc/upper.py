import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3.h3a import contrast_table, subtask_table, unit_table
from s3.validate import agent_units
u = unit_table(subtask_table()); cols = ["log_m_O", "log_m"]
for s in range(1, 7):
    t = contrast_table(u, cols, sorted(u.pair.unique()), np.random.default_rng(s))[0]
    g = t[t.layout == "random1"]; print("seed", s, dict(zip(g.metric, np.exp(g.hi).round(4))))
a = agent_units(pd.read_csv("results/s3a_h3b_v1.csv")); a = a[a.layout == "random1"]
rng = np.random.default_rng(0); n = a[a.partner == "normal_partner"].log_m.dropna().values
for p in ("bias1_mid", "bias8_mid"):
    x = a[a.partner == p].log_m.dropna().values
    b = np.exp(x[rng.integers(0, len(x), (4000, len(x)))].mean(1) - n[rng.integers(0, len(n), (4000, len(n)))].mean(1))
    print(p, "random1 both-sides ratio", round(float(np.exp(x.mean() - n.mean())), 4), np.percentile(b, [2.5, 97.5]).round(3))
