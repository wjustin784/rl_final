"""The nine partners of S3-A version 3 one by one: only the speed differs between them. Report only (after the results were seen).

  python -W ignore -m s3.v3.by_partner

From the games of the formal likeness run; averages of the three maps, every map counts the same.
"""
import numpy as np, pandas as pd
from s3.h3a import LAYOUTS
from s3.v3.partners import NAMES, share
from s3.v3.validate import METRICS, games, people


def not_waiting(x):
    return x.assign(not_waiting=x.efficiency / (x.speed * x.path))      # efficiency = speed x path x share of steps without waiting


if __name__ == "__main__":
    d = pd.read_csv("results/s3a_v3_likeness_v1.csv"); m = d[d.partner.isin(NAMES)]; t = not_waiting(games(m)); h = not_waiting(people()[0])
    g = t.groupby(["partner", "layout"])[[*METRICS, "not_waiting"]].mean().groupby("partner").mean()
    n = m.groupby(["partner", "layout"])[["par_std_n_O", "par_std_n_D", "par_dec_11_onion", "par_dec_11_soup"]].sum()
    g["onion jobs"] = (n.par_std_n_O / (n.par_std_n_O + n.par_std_n_D)).groupby("partner").mean()
    g["onion when both possible"] = (n.par_dec_11_onion / (n.par_dec_11_onion + n.par_dec_11_soup)).groupby("partner").mean()
    g.insert(0, "copied people act", [np.mean([share(l, p) for l in LAYOUTS]) for p in g.index])
    print("average of the three maps\n" + g.T.round(3).to_string())
    print("\ncopied people act, per map\n" + pd.DataFrame({l: [share(l, p) for p in NAMES] for l in LAYOUTS}, index=NAMES).T.round(2).to_string())
    print("\nspeed of the partner, per map\n" + t.pivot_table(index="layout", columns="partner", values="speed").round(2).to_string())
    print("\nmiddle 80% per map (10% / 90%)")
    for k, x in (("people", h), ("S3-A", t), ("R", games(d[d.partner.str.startswith("bias")]))):
        q = x.groupby("layout")[list(METRICS)].quantile([.1, .9]).unstack().round(2); print(k + "\n" + q.to_string())
    print("\nshare of steps without waiting, per map: " + "; ".join(f"{k} " + " ".join(f"{x[x.layout == l].not_waiting.mean():.2f}" for l in LAYOUTS) for k, x in (("people", h), ("S3-A", t))))
