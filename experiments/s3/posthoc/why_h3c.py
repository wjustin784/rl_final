"""Post-hoc, report only: why did H3c fail? Counts of work, time per subtask, stuck games."""
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
d = pd.read_csv("results/s3a_h3c_v1.csv")
d["stuck"] = d.max_gap >= 50
LEV = ["normal_partner"] + [f"slow_{k}_s{i}" for k in ("soup", "onion", "both") for i in (1, 2, 3)]
for lay in ("random1", "random3", "unident_s"):
    g = d[(d.layout == lay) & (d.ego == "normal_partner")].groupby("partner")
    t = pd.DataFrame(dict(
        score=g.reward.mean(), stuck=g.stuck.mean(),
        ego_onions=g.ego_PLACEMENT_IN_POT.mean(), ego_deliver=g.ego_delivery.mean(),
        par_onions=g.par_PLACEMENT_IN_POT.mean(), par_deliver=g.par_delivery.mean(),
        ego_T_O=g.ego_T_O.mean(), ego_T_D=g.ego_T_D.mean(), ego_N_O=g.ego_N_O.mean(), ego_N_D=g.ego_N_D.mean()))
    t["step/O"], t["step/D"] = t.ego_T_O / t.ego_N_O, t.ego_T_D / t.ego_N_D
    t["ego_share_deliver"] = t.ego_deliver / (t.ego_deliver + t.par_deliver)
    t["ego_share_onions"] = t.ego_onions / (t.ego_onions + t.par_onions)
    print(f"\n#### {lay}: ego = does both"); print(t.reindex(LEV).round(2).to_string())
print("\n#### stuck games (no progress for 50 steps or more), both positions")
print(d.groupby(["layout", "ego", "partner"]).stuck.mean().unstack("partner")[LEV].round(2).to_string())
