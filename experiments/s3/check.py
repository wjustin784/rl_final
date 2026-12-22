"""Partner-side check (S3_METRICS.md section 5, appendix B point 17).

  python -m s3.check results/s3a_partner_check_v1.csv            leak and forced choices (before H3c)
  python -m s3.check results/s3a_h3c_v1.csv --final              also judge the 50/50 choices
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from s3.h3a import BASE as OUT
from s3.partners import SIDES, partner_names

LEAK_MAX, BAND = 0.10, (0.45, 0.55)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def table(d):
    rows = []
    for name in partner_names():
        g = d[d.partner == name].sum(numeric_only=True)
        kind = name[:-3]
        r = dict(partner=name, games=int((d.partner == name).sum()), inserted=int(g.par_ins_judged_O + g.par_ins_judged_D))
        if kind in SIDES and len(SIDES[kind]) == 1:
            fast = "D" if SIDES[kind] == "O" else "O"
            r["wrong_side_judged"] = int(g[f"par_ins_judged_{fast}"])
            r["wrong_side_label"] = g[f"par_ins_label_{fast}"] / r["inserted"]
            r["no_later_pickup"] = g.par_ins_label_U / r["inserted"]
        r["forced"] = int(sum(g[f"par_dec_{s}_{j}"] for s in ("00", "01", "10") for j in ("onion", "soup")))
        r["forced_wrong"] = int(g.par_dec_00_soup + g.par_dec_10_soup + g.par_dec_01_onion)
        k, n = int(g.par_dec_11_onion), int(g.par_dec_11_onion + g.par_dec_11_soup)
        r["free"], r["free_onion"] = n, k / n
        r["free_lo"], r["free_hi"] = wilson(k, n)
        r["fail_rate"] = g.par_failed / g.par_acted
        on = g.par_pickup_onion_from_O + g.par_PLACEMENT_IN_POT
        di = g.par_pickup_dish_from_D + g.par_SOUP_PICKUP + g.par_delivery
        r["onion_share"] = on / (on + di)                       # S2's s, pooled over games (report only)
        r["switch_rate"] = g.par_sr_switch / g.par_sr_pairs     # windows of 50 actions (report only)
        r["LM"] = (g.par_std_L_O + g.par_std_L_D) / (g.par_std_M_O + g.par_std_M_D)
        r["invalid_other"] = g.par_int_other / g.par_int_n_int
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    t = table(d)
    one_side = t.partner.str.contains("slow_soup|slow_onion")
    res = dict(source=a.csv, games=len(d),
               judged_side_zero=bool((t.wrong_side_judged[one_side] == 0).all()),
               leak_ok=bool((t.wrong_side_label[one_side] <= LEAK_MAX).all()), max_leak=float(t.wrong_side_label[one_side].max()),
               forced_ok=bool((t.forced_wrong == 0).all()))
    if a.final:
        res["free_ok"] = bool(((t.free_lo >= BAND[0]) & (t.free_hi <= BAND[1])).all())
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(t.round(4).to_string(index=False))
    print(json.dumps(res, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"check_{Path(a.csv).stem}.csv", index=False)
    (OUT / f"check_{Path(a.csv).stem}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
