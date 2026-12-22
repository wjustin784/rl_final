"""Where the 12 bars come from, and what 'weak' and 'strong' mean on each side."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3.h3a import subtask_table, unit_table
from s3.validate import agent_units
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
u = unit_table(subtask_table())
print("=== HUMANS: lowest / highest third of player x game units by L/T (grouped on odd subtasks, compared on even)")
grp = {}
for lay in ("random1", "random3", "unident_s"):
    g = u[u.layout == lay].sort_values("group_LT", kind="stable"); k = len(g) // 3
    w, s = g.head(k), g.tail(k)
    for name, x in (("weak", w), ("strong", s)):
        for p in x.pid: grp.setdefault(p, []).append((lay, name))
        print(f"  {lay} {name:6s} n={k} of {len(g)}  L/T(group) {x.group_LT.min():.2f}-{x.group_LT.max():.2f}  m {np.exp(x.log_m.mean()):.3f}  L/M {np.exp(x.log_LM.mean()):.3f}")
    print(f"     ratio: m {np.exp(w.log_m.mean() - s.log_m.mean()):.2f}  L/M {np.exp(w.log_LM.mean() - s.log_LM.mean()):.2f}")
both = [p for p, v in grp.items() if len({n for _, n in v}) == 2]
print("  players that are weak on one map and strong on another:", both, "of", len(grp))
pairs = u.groupby(["layout", "trial"]).pid.nunique()
a = pd.read_csv("results/s3a_h3b_v1.csv"); r = agent_units(a)
v = r.groupby(["layout", "partner"])[["log_LM", "log_e", "log_m"]].mean().reset_index()
v["LT"] = np.exp(v.log_LM + v.log_e + v.log_m)
v[["bias", "stage"]] = v.partner.str.extract(r"(bias\d+)_(mid|final)"); v = v.dropna(subset=["bias"])
score = a.groupby(["layout", "partner"]).reward.mean()
print("\n=== R: mid / final of the same bias agent (NOT grouped by L/T)")
for lay in ("random1", "random3", "unident_s"):
    w = v[v.layout == lay].pivot(index="bias", columns="stage", values=["log_LM", "log_m", "LT"]).dropna()
    if lay == "random1": w = w.drop("bias10")
    s = pd.DataFrame({st: [score[(lay, f"{b}_{st}")] for b in w.index] for st in ("mid", "final")}, index=w.index)
    alls = pd.DataFrame({st: [score[(lay, f"bias{i}_{st}")] for i in range(1, 11)] for st in ("mid", "final")})
    print(f"  {lay}: {len(w)} bias agents {list(w.index)}")
    print(f"     L/M mid {np.exp(w[('log_LM','mid')].mean()):.3f} final {np.exp(w[('log_LM','final')].mean()):.3f} ratio {np.exp((w[('log_LM','mid')]-w[('log_LM','final')]).mean()):.2f} | m mid {np.exp(w[('log_m','mid')].mean()):.3f} final {np.exp(w[('log_m','final')].mean()):.3f} ratio {np.exp((w[('log_m','mid')]-w[('log_m','final')]).mean()):.2f}")
    print(f"     mid has the lower L/T in {(w[('LT','mid')] < w[('LT','final')]).sum()}/{len(w)}; mid has the lower TEAM SCORE in {(s.mid < s.final).sum()}/{len(s)} of these, {(alls.mid < alls.final).sum()}/10 of all; mean team score of all ten: mid {alls.mid.mean():.0f}, final {alls.final.mean():.0f}")
