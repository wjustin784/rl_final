"""People, S3-A version 3 and R side by side: raw values per 400 steps, from the games of the formal likeness run. Report only.

  python -W ignore -m s3.v3.raw_values

R partners that hardly ever finish a standard job have no value; the share of such games is printed.
"""
import pandas as pd
from s3.h3a import LAYOUTS
from s3.v3.partners import NAMES
from s3.v3.validate import METRICS, games, people


def beyond(G, c, l, sign):
    """Share of R's games on this map that lie above (sign 1) or below (-1) every segment of every person."""
    r, h = (sign * G[k][G[k].layout == l][c].dropna() for k in ("R", "people")); return (r > h.max()).mean()


if __name__ == "__main__":
    d = pd.read_csv("results/s3a_v3_likeness_v1.csv"); G = {"people": people()[0], "S3-A": games(d[d.partner.isin(NAMES)]), "R": games(d[d.partner.str.startswith("bias")])}
    for c in METRICS:
        print(f"{c}: mean per map ({', '.join(LAYOUTS)}) | average of the maps (middle 80%)")
        for k, x in G.items(): g = x.groupby("layout")[c]; m = g.mean(); print(f"   {k:7s}" + " ".join(f"{m[l]:.2f}" for l in LAYOUTS) + f" | {m.mean():.3f} ({g.quantile(.1).mean():.2f}-{g.quantile(.9).mean():.2f})")
    print("games without a value: " + "; ".join(f"{k} {x.speed.isna().mean():.0%} (" + " ".join(f"{x[x.layout == l].speed.isna().mean():.0%}" for l in LAYOUTS) + ")" for k, x in G.items()))
    print("R games faster than every person: " + " ".join(f"{beyond(G, 'speed', l, 1):.0%}" for l in LAYOUTS) + "; with a less direct path than every person: " + " ".join(f"{beyond(G, 'path', l, -1):.0%}" for l in LAYOUTS))
