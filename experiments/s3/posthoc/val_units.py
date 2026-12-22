"""Post-hoc, report only: which players drive the validation ratios; leave-one-pair-out."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from s3.h3a import subtask_table, unit_table, contrast
from s3.split import load_split
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
u = unit_table(subtask_table()); cal, val = load_split()
v = u[u.pair.isin(val)].reset_index(drop=True)
for lay in ("random1", "random3", "unident_s"):
    g = v[v.layout == lay].sort_values("group_LT"); k = len(g) // 3
    g = g.assign(grp=["weak"] * k + ["mid"] * (len(g) - 2 * k) + ["strong"] * k, m=np.exp(g.log_m), LM=np.exp(g.log_LM))
    print(f"\n{lay}: n = {len(g)}, groups of {k}")
    print(g[g.grp != "mid"][["grp", "pair", "pid", "trial", "group_LT", "m", "LM"]].round(3).to_string(index=False))
cols = ["log_m_O", "log_m_D", "log_m", "log_LM_O", "log_LM"]
def est(ps):
    w = u[u.pair.isin(ps)].reset_index(drop=True); c = contrast(w, cols, np.ones((1, len(w))))
    return {k: round(float(np.exp(c[k][0, -1])), 3) for k in cols}
print("\nvalidation, all its pairs:", est(val))
for p in sorted(val): print("  without", p, est([q for q in val if q != p]))
print("calibration, all its pairs:", est(cal))
for p in sorted(cal): print("  without", p, est([q for q in cal if q != p]))
