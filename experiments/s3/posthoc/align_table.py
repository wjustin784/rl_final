"""Post-hoc, report only: S3 partners next to the validation humans on all four terms, as ratios and as raw levels."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3.h3a import subtask_table, unit_table, contrast_table, LAYOUTS
from s3.validate import agent_units
from s3.split import load_split
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
u = unit_table(subtask_table()); cal, val = load_split(); cols = ["log_LT", "log_LM", "log_e", "log_m", "log_m_O", "log_LM_O"]
for name, ps in (("calibration", cal), ("validation", val), ("all pairs", sorted(u.pair.unique()))):
    t = contrast_table(u[u.pair.isin(ps)].reset_index(drop=True), cols, sorted(ps), np.random.default_rng(4))[0]
    t = t[t.layout == "average"]; print(f"human weak/strong, {name}:", {r.metric[4:]: f"{np.exp(r.est):.2f} [{np.exp(r.lo):.2f}, {np.exp(r.hi):.2f}]" for r in t.itertuples()})
a = agent_units(pd.read_csv("results/s3a_h3c_v1.csv")); a = a[a.ego == "normal_partner"]
for s in ("", "_O"): a["log_LT" + s] = a["log_LM" + s] + a["log_e" + s] + a["log_m" + s]
g = a.groupby(["partner", "layout"])[["log_LT", "log_LM", "log_e", "log_m", "log_m_O", "log_LM_O"]].mean()
print("\nS3 partner / normal partner, average over maps")
r = pd.DataFrame({p: np.exp((g.loc[p] - g.loc["normal_partner"]).mean()) for p in g.index.levels[0] if p != "normal_partner"}).T
print(r.round(2).to_string())
print("\nraw level of m (useful steps per step that could be used)")
h = []
for lay in LAYOUTS:
    x = u[u.layout == lay].sort_values("group_LT", kind="stable"); k = len(x) // 3
    h.append(dict(layout=lay, weak=np.exp(x.head(k).log_m.mean()), strong=np.exp(x.tail(k).log_m.mean()), **{p: np.exp(g.loc[(p, lay), "log_m"]) for p in ("normal_partner", "slow_both_s1", "slow_both_s2", "slow_both_s3")}))
print(pd.DataFrame(h).round(2).to_string(index=False))
