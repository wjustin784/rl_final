"""Do the same egos score differently with S3-A, with the human proxy S5 and with R? Per-game returns, map by map (post-hoc, report only).

  python -W ignore -m s3.v2.return_dist

There are no per-game scores of these egos with real people. S5 is the team's behaviour clone of the 2019 human games; both versions are read
from git (12-14 and the one retrained on 12-15). The same seven methods, five checkpoints and two seats everywhere.
"""
import io, subprocess
import numpy as np, pandas as pd
from s3.v2.rank_report import LAYOUTS, PARTS
from s3.v2.rank import METHODS

NAME = dict(zip(("sp", "e3t", "fcp", "mep", "hsp", "traj", "cole"), ("SP", "E3T", "FCP", "MEP", "HSP", "TrajeDi", "COLE")))
OLD, NEW = "origin/main:experiments/results/step4_20261214/ranking/episodes.csv", "refs/check/main:experiments/results/analysis/filtered_20261215/ranking/episodes.csv"
KEY = ["layout", "method", "ego_seed", "ego_pos"]


def load():
    """One row per game: KEY, pool, reward, w. Within a pool every partner of S3-A weighs as in the pool (p = 1 twice, it has twice the games)."""
    d = pd.read_csv("results/s3a_v2_rank_explore_v1.csv"); s = d[d.pool == "S3"]; out = [d[d.pool == "R"].assign(pool="R"), s.assign(pool="S3-A")]
    out += [s[s.partner.isin(p)].assign(pool=f"S3-A {k}") for k, p in PARTS.items()] + [s[s.partner == "near_0491"].assign(pool="S3-A slowest")]
    for name, ref in (("S5", OLD), ("S5 new", NEW)):
        e = pd.read_csv(io.BytesIO(subprocess.check_output(["git", "show", ref]))); e["method"] = e.method.replace({"trajedi": "traj"}); out.append(e[e.pool == "S5"].assign(pool=name))
    return pd.concat([x[KEY + ["pool", "reward"]] for x in out], ignore_index=True)


def above(a, b):
    """Chance that a random game of a scores higher than a random game of b (ties count half)."""
    a, b = np.sort(a), np.sort(b); return float((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / 2 / len(b))


def overlap(a, b, step=20):
    """Shared area of the two histograms, one bin per soup (20 points)."""
    k = np.arange(0, max(a.max(), b.max()) + 2 * step, step) - step / 2; p, q = (np.histogram(x, k)[0] / len(x) for x in (a, b)); return float(np.minimum(p, q).sum())


if __name__ == "__main__":
    t = load(); pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
    assert set(t.method) == set(METHODS), set(t.method)
    print(t.groupby(["pool", "layout"]).size().unstack().to_string())
    q = lambda x: f"{x.mean():5.0f} ({x.quantile(.1):3.0f}-{x.quantile(.9):3.0f})"
    print("\nmean (10th-90th percentile) of single games")
    for l in LAYOUTS:
        print(l); print(t[t.layout == l].groupby(["method", "pool"]).reward.apply(q).unstack().loc[list(METHODS)].rename(NAME).to_string())
    print("\nsame ego: S3-A against S5, per map and method")
    for other in ("S3-A", "S3-A slowest", "R"):
        for s5 in ("S5", "S5 new"):
            for l in LAYOUTS:
                g = {k: x.reward.to_numpy() for k, x in t[t.layout == l].groupby(["pool", "method"])}; r = []
                for m in METHODS:
                    a, b = g[other, m], g[s5, m]; r.append((a.mean() - b.mean(), above(a, b), overlap(a, b), a.mean() / b.mean()))
                r = np.array(r); print(f"  {other:13} - {s5:7}{l:10} mean diff {r[:, 0].mean():+6.0f} (methods {r[:, 0].min():+.0f} to {r[:, 0].max():+.0f}); higher in {r[:, 1].mean():.0%} of random pairs; overlap {r[:, 2].mean():.0%} ({r[:, 2].min():.0%}-{r[:, 2].max():.0%}); ratio {r[:, 3].mean():.2f}")
    print("\nshare of games under 2 soups (40 points)"); print(t.assign(z=t.reward < 40).groupby(["pool", "layout"]).z.mean().unstack().round(3).to_string())
