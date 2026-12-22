"""Post-hoc, report only: the same script at eight speeds, what changes besides speed?

  python -W ignore -m s3.v2.only_speed

Data: the 2,304 games of judgement A, every partner with the same 12 egos, seats and maps (288 games each). Writes nothing.
"""
import numpy as np, pandas as pd
from s3.h3a import LAYOUTS
from s3.v2 import validate as V
from s3.v2.pool import names

own = list(dict.fromkeys(names())); d = pd.read_csv("results/s3a_v2_likeness_v1.csv"); d = d[d.partner.isin(own)]; assert len(d) == 2304
t = V.agent_table(d, own[-1]); geo = lambda x: np.exp(np.log(x.dropna()).mean())
print("1. per partner, three maps averaged (speed = multiple of p = 1; waiting = share of time lost to soups and to the teammate)")
row = {}
for p in own:
    g, x = d[d.partner == p], t[t.partner == p]; per = lambda f: np.mean([f(g[g.layout == l]) for l in LAYOUTS])
    std = lambda g, k: (g[f"par_std_{k}_O"] + g[f"par_std_{k}_D"]).sum()
    row[p] = {"speed": np.mean([geo(x[x.layout == l].speed) for l in LAYOUTS]), "path L/M": np.mean([geo(x[x.layout == l].path) for l in LAYOUTS]),
              "waiting": per(lambda g: (std(g, "W_pot") + std(g, "W_coll")) / std(g, "T")),
              "onion if both open": g.par_dec_11_onion.sum() / (g.par_dec_11_onion + g.par_dec_11_soup).sum(),
              "wrong forced choices": int((g.par_dec_10_soup + g.par_dec_01_onion + g.par_dec_00_soup).sum()), "forced choices": int((g.par_dec_10_onion + g.par_dec_10_soup + g.par_dec_01_onion + g.par_dec_01_soup + g.par_dec_00_onion + g.par_dec_00_soup).sum()),
              "onion share of time": per(lambda g: g.par_T_O.sum() / (g.par_T_O + g.par_T_D).sum()), "switch rate": per(lambda g: g.par_sr_switch.sum() / g.par_sr_pairs.sum()),
              "useless INTERACT": per(lambda g: (g.par_int_repress + g.par_int_early + g.par_int_other).sum() / g.par_int_n_int.sum()), "script errors": int(g.par_failed.sum())}
print(pd.DataFrame(row).T.round(3).to_string())
print("\n2. path L/M per map"); print(pd.DataFrame({l: {p: geo(t[(t.partner == p) & (t.layout == l)].path) for p in own} for l in LAYOUTS}).round(3).to_string())
print("\n3. slowest third against fastest third: ratio, 95% interval from 2,000 resamples of the 12 egos")
slow, fast = own[:3], own[-2:]; rng = np.random.default_rng(0); egos = sorted(d.ego.unique())
def stat(dd, k):
    out = []
    for l in LAYOUTS:
        v = []
        for ps in (slow, fast):
            a = dd[k][l][ps[0]] if len(ps) == 1 else sum(dd[k][l][p] for p in ps)
            v.append(a[0] / a[1])
        out.append(v[0] / v[1])
    return np.exp(np.mean(np.log(out)))
d["_L"], d["_M"] = d.par_std_L_O + d.par_std_L_D, d.par_std_M_O + d.par_std_M_D; d["_T"] = d.par_std_T_O + d.par_std_T_D
d["_ext"] = d.par_std_W_pot_O + d.par_std_W_pot_D + d.par_std_W_coll_O + d.par_std_W_coll_D; d["_free"] = d._T - d._ext
pairs = {"speed m": ("_M", "_free"), "path L/M": ("_L", "_M"), "not waiting e": ("_free", "_T"), "overall L/T": ("_L", "_T")}
sums = {k: d.groupby(["layout", "partner", "ego"])[list(v)].sum() for k, v in pairs.items()}
def table(w): return {k: {l: {p: (sums[k].loc[l, p].loc[egos].values * w[:, None]).sum(0) for p in slow + fast} for l in LAYOUTS} for k in pairs}
base = table(np.ones(len(egos))); boots = [table(rng.multinomial(len(egos), np.full(len(egos), 1 / len(egos))).astype(float)) for _ in range(2000)]
for k in pairs: b = [stat(x, k) for x in boots]; print(f"   {k:14s} {stat(base, k):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]")
