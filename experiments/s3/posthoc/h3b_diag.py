"""Post-hoc, report only: how much data is behind each R value, why NA, and how marginal random1 is."""
import sys, json, zlib; sys.path.insert(0, ".")
import numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
from s3.validate import agent_units
d = pd.read_csv("results/s3a_h3b_v1.csv"); d["stuck"] = d.max_gap >= 50
u = agent_units(d)
for lay in ("random1", "random3", "unident_s"):
    g = d[d.layout == lay].groupby("partner"); k = u[u.layout == lay].groupby("partner")
    t = pd.DataFrame(dict(std_O=g.par_std_n_O.sum(), std_D=g.par_std_n_D.sum(),
        units_O=k.log_m_O.count(), units_D=k.log_m_D.count(), units=k.log_m.count(), m=np.exp(k.log_m.mean()),
        onions_box=g.par_pickup_onion_from_O.mean(), onions_pot=g.par_PLACEMENT_IN_POT.mean(), deliver=g.par_delivery.mean(),
        ego_onions_pot=g.ego_PLACEMENT_IN_POT.mean(), ego_deliver=g.ego_delivery.mean(), stuck=g.stuck.mean()))
    print(f"\n#### {lay} (of 32 units per partner)"); print(t.round(2).to_string())
