"""EXPLORATORY: do partners that copy the rhythm of ten pairs look like the OTHER nine pairs? (report only, writes nothing)

  python -W ignore -m s3.v2.rhythm_crossval results/s3a_closer_pilot_v1.csv

Which person a game of rhy_ copied follows from its random seed (checked below against the number of steps the partner acted). 1,000 random splits of the
19 pairs: the games that copied one of the ten pairs (every copied player-game counts the same) against the 400-step segments of the other nine.
Raw values, no lining up. For comparison: version 2 and R against the same nine pairs, and the ten pairs themselves (people against people).
"""
import json, random, sys, zlib
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W
from s3 import metrics as M
from s3.games import KEY
from s3.h3a import LAYOUTS, MIN_SUB
from s3.replay import load_games
from s3.v2 import validate as V
from s3.v2.pool import names as v2_names
from s3.v2.rhythm import FILE
from s3.v2.rhythm_report import PILOT, units

COLS = {"speed": "m", "path": "LM", "efficiency": "LT"}


def sources():
    """{map: nine lists of (trial, pid, pair)} in the order of human_rhythm.json."""
    v = {l: [] for l in LAYOUTS}
    for meta, log in load_games():
        for i in (0, 1):
            lab = M.label_steps(log, i); own = [q for q in M.subtasks(log, i, lab) if q["std"] and q["kept"]]
            if len(own) < MIN_SUB: continue
            c = np.concatenate([lab["cls"][q["t0"]:q["t1"] + 1] for q in own]); c = c[(c != M.W_POT) & (c != M.W_COLL)]; v[meta["layout"]].append(((c == M.EFF).mean(), "".join("1" if x == M.EFF else "0" for x in c), (meta["trial"], meta["pid"][i], tuple(sorted(meta["pid"])))))
    f, out = json.loads(FILE.read_text())["ninths"], {}
    for l, x in v.items():
        x = sorted(x, key=lambda r: r[0]); parts = np.array_split(np.arange(len(x)), 9); out[l] = [[x[i][2] for i in p] for p in parts]; assert [[x[i][1] for i in p] for p in parts] == f[l], l
    return out, f


if __name__ == "__main__":
    src, seq = sources(); d = pd.read_csv(sys.argv[1]); d = d[d.partner.str.startswith("rhy")].reset_index(drop=True); who, ok = [], []
    for key, g in d.groupby(KEY, sort=False):
        l, k = key[1], int(key[3][4:]) - 1; r = random.Random(zlib.crc32("|".join(map(str, key)).encode()) % 2 ** 31)
        for row in g.sort_values("episode").itertuples():
            j = r.choice(range(len(seq[l][k]))); s = seq[l][k][j]; t = r.randrange(len(s)); who.append((row.Index, src[l][k][j])); ok.append(sum(s[(t + 1 + n) % len(s)] == "1" for n in range(400)) == row.par_acted)
    print(f"{len(d)} games, copied person recovered in {np.mean(ok):.1%}"); assert all(ok)
    d.loc[[i for i, _ in who], "src"] = pd.Series([w for _, w in who], index=[i for i, _ in who]); t = units(d).assign(src=d.src.values, pair=[w[2] for w in d.src]); t["copied"] = list(zip(t.layout, t.src))
    seg, _ = V.human_table(); pair = {(m["layout"], m["trial"]): tuple(sorted(m["pid"])) for m, _ in load_games()}; seg["pair"] = [pair[x] for x in zip(seg.layout, seg.trial)]
    old = pd.read_csv(PILOT); v2 = V.pick(units(old), v2_names()); a = pd.read_csv("results/s3a_v2_likeness_v1.csv"); R = units(a[a.partner.str.startswith("bias")].reset_index(drop=True))
    pairs = sorted(seg.pair.unique()); rng = np.random.default_rng(zlib.crc32(b"rhythm-crossval")); rows = []
    for b in range(1000):
        ten = {pairs[i] for i in rng.permutation(len(pairs))[:10]}
        for l in LAYOUTS:
            x, y = t[(t.layout == l) & t.pair.isin(ten)], seg[(seg.layout == l) & ~seg.pair.isin(ten)]; own = seg[(seg.layout == l) & seg.pair.isin(ten)]
            for name, c in COLS.items():
                u, h = x.dropna(subset=[c]), y[c].dropna(); w = 1 / u.groupby("copied")[c].transform("size")
                rows.append((b, l, name, W(u[c], h, w), W(v2[v2.layout == l][c].dropna(), h), W(R[R.layout == l][c].dropna(), h), W(own[c].dropna(), h)))
    z = pd.DataFrame(rows, columns=["split", "map", "metric", "rhythm", "version 2", "R", "ten pairs"])
    print("\ndistance to the nine unused pairs, median over 1,000 splits"); print(z.groupby(["metric", "map"], sort=False)[["rhythm", "version 2", "R", "ten pairs"]].median().round(3).to_string())
    print("\nshare of splits in which the rhythm partners are closer to the unused people than ..."); print(pd.DataFrame({k: (z.rhythm < z[k]).groupby([z.metric, z.map], sort=False).mean() for k in ("version 2", "R", "ten pairs")}).round(3).to_string())
    lim = z.groupby(["metric", "map"], sort=False)["ten pairs"].quantile(.95).rename("limit"); z = z.join(lim, on=["metric", "map"])
    print("\nshare of splits inside the limit (95th percentile of people against people): " + ", ".join(f"{k} {(z[k] <= z.limit).mean():.0%}" for k in ("rhythm", "version 2", "R", "ten pairs"))); print((z.assign(i=z.rhythm <= z.limit).groupby(["metric", "map"], sort=False).i.mean()).round(2).to_dict())
