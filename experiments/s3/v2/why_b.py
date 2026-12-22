"""Post-hoc, report only (written after the verdict): why did version 2 fail judgement B on unident_s?

  python -W ignore -m s3.v2.why_b

1. Is it the new baseline partner (p = 0.947 instead of 1)? The baseline is put back to p = 1 (1,600 new games).
2. Does the partner have slack? Share of its dish trips that it spends waiting for soup, next to the "onions only" ego.
"""
import json, multiprocessing as mp, os
import numpy as np, pandas as pd
from s3 import h3c as V1
from s3.games import EGOS
from s3.v2 import h3c as B, run

MAP, FILE = "unident_s", "results/s3a_v2_h3c_posthoc_p1_unident_s.csv"


def baseline(new, one, old):
    ps1 = json.loads(V1.POOL.read_text())["p"]["slow_both"]; at = lambda d: d[d.layout == MAP]
    cases = {"version 2 as judged, baseline 0.947": (at(new).assign(partner=lambda x: x.partner.map(B.AS_V1)), B.P),
             "version 2, baseline p = 1": (pd.concat([at(new)[at(new).partner != run.BASELINE], one]).assign(partner=lambda x: x.partner.map({**B.AS_V1, "near_1000": V1.NORMAL})), B.P),
             "version 1, slow on both sides, baseline p = 1": (at(old), ps1)}
    for name, (d, ps) in cases.items():
        t, v = B.judge(d, np.random.default_rng(B.SEED), ps); t = t[t.item.isin(["2", "2 (A2)", "4", "4 (A2)"])]
        print(f"\n{name}; p {[round(ps[l], 3) for l in V1.LEVELS]}; {'PASS' if v['pass'] else 'not passed'}"); print(t[["name", "est", "lo", "hi", "ok"]].round(4).to_string(index=False))


def slack(new, old):
    d = pd.concat([old.assign(version="1"), new.assign(version="2")]); d = d[d.ego == V1.ONION_ONLY]
    g = d.groupby(["version", "partner", "layout"])[["par_std_W_pot_D", "par_std_T_D"]].sum(); w = (g.par_std_W_pot_D / g.par_std_T_D).unstack("layout")
    keep = [("1", p) for p in (V1.NORMAL, "slow_both_s1", "slow_both_s2", "slow_both_s3")] + [("2", p) for p in (run.BASELINE, *B.SLOW.values())]
    print('\nshare of the partner\'s dish trips spent waiting for soup, next to the "onions only" ego'); print(w.loc[keep].round(2).to_string())


if __name__ == "__main__":
    if not os.path.exists(FILE):
        with mp.get_context("fork").Pool(8) as pool:
            r = pool.map(run.work, [dict(stage="v2_h3c", layout=MAP, ego=e, partner="near_1000", ego_pos=p, n=200) for e in EGOS for p in (0, 1)], chunksize=1)
        pd.DataFrame([x for y in r for x in y]).to_csv(FILE, index=False)
    new, one, old = (pd.read_csv(f) for f in ("results/s3a_v2_h3c_v1.csv", FILE, "results/s3a_h3c_v1.csv"))
    baseline(new, one, old); slack(new, old)
