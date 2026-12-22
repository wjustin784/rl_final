"""Post-hoc, report only: the project's own logic on one ruler. Where do humans, R and the S3 partners lie on each term?

speed  m, as a multiple of a fast reference on the same map: the strong third of humans for humans, the normal partner
       (same ego) for agents. Raw levels are not comparable because of the recording rate (S3_METRICS.md 0.6).
path   L/M, raw level (comparable).
Humans: one value per player x game, all standard subtasks. Agents: one value per three games, averaged per partner.
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table
from s3.validate import agent_units
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
sub = subtask_table(); key = ["layout", "trial", "pair", "pid"]
v = add_terms(sub.groupby(key)[COUNTS].sum())[["m", "LM"]][sub.groupby(key).size() >= MIN_SUB].reset_index()
u = unit_table(sub); v = v.merge(u[["layout", "trial", "pid", "group_LT"]], on=["layout", "trial", "pid"])
R = agent_units(pd.read_csv("results/s3a_h3b_v1.csv")); S = agent_units(pd.read_csv("results/s3a_h3c_v1.csv"))
own = lambda d: np.exp(d.groupby(["layout", "partner"])[["log_m", "log_LM"]].mean())
q = lambda x: " ".join(f"{k:.2f}" for k in np.percentile(x, [5, 25, 50, 75, 95]))
for lay in LAYOUTS:
    h = v[v.layout == lay].sort_values("group_LT", kind="stable"); k = len(h) // 3; ref = np.exp(np.log(h.m.tail(k)).mean())
    r, s = own(R).loc[lay], own(S[S.ego == "normal_partner"]).loc[lay]
    hm, rm, sm = h.m / ref, (r.log_m / r.log_m["normal_partner"]).drop("normal_partner").dropna(), s.log_m / s.log_m["normal_partner"]
    rp, sp = r.log_LM.drop("normal_partner").dropna(), s.log_LM
    print(f"\n===== {lay}: {len(h)} human player-games, {len(rm)} of 20 R partners measurable on both sides together")
    print(f"speed  humans 5/25/50/75/95%: {q(hm)} | weak third mean {np.exp(np.log(hm.head(k)).mean()):.2f}, range {hm.head(k).min():.2f}-{hm.head(k).max():.2f}")
    print(f"       R sorted: {np.sort(rm.values).round(2).tolist()}")
    print(f"       S3 slow_both {[round(sm['slow_both_s%d' % i], 2) for i in (1, 2, 3)]}, slow_onion {[round(sm['slow_onion_s%d' % i], 2) for i in (1, 2, 3)]}")
    print(f"       humans slower than the slowest R partner ({rm.idxmin()} {rm.min():.2f}): {(hm < rm.min()).mean():.0%}; than the second slowest ({rm.sort_values().index[1]} {rm.sort_values().iloc[1]:.2f}): {(hm < rm.sort_values().iloc[1]).mean():.0%}; than the R median ({rm.median():.2f}): {(hm < rm.median()).mean():.0%}")
    print(f"path   humans 5/25/50/75/95%: {q(h.LM)} | weak third {np.exp(np.log(h.LM.head(k)).mean()):.2f}, strong third {np.exp(np.log(h.LM.tail(k)).mean()):.2f}")
    print(f"       R sorted: {np.sort(rp.values).round(2).tolist()}")
    print(f"       normal partner {sp['normal_partner']:.2f} (lower than {(h.LM > sp['normal_partner']).mean():.0%} of humans), with FCP {r.log_LM['normal_partner']:.2f}; slow_both_s2 {sp['slow_both_s2']:.2f} (lower than {(h.LM > sp['slow_both_s2']).mean():.0%}), slow_onion_s2 {sp['slow_onion_s2']:.2f} (lower than {(h.LM > sp['slow_onion_s2']).mean():.0%})")
print("\n===== does the S3 speed ratio depend on who it plays with? (both sides, per ego, mean of logs over maps)")
w = S.groupby(["ego", "layout", "partner"]).log_m.mean().unstack("partner"); w = w.sub(w["normal_partner"], axis=0).groupby("ego").mean()
print(np.exp(w[["slow_both_s1", "slow_both_s2", "slow_both_s3", "slow_onion_s2"]]).round(3).to_string())
