"""Which ranks of the exploratory ranking can be told apart? (post-hoc, report only, writes nothing)

  python -W ignore -m s3.v2.rank_pairs

A pair of methods is told apart when the 95% interval of their score difference (checkpoints and games resampled) excludes 0.
"""
import itertools
import numpy as np, pandas as pd
from scipy.stats import rankdata
from s3.v2 import rank_report as R
from s3.v2.rank import METHODS
M, L = list(METHODS), R.LAYOUTS; N = dict(sp="SP", e3t="E3T", fcp="FCP", mep="MEP", hsp="HSP", traj="TrajeDi", cole="COLE")


def load():
    """{pool: {map: scores[resample, method]}}; 'two' = random1 and random3 averaged, 'all' = the three maps."""
    d = pd.read_csv("results/s3a_v2_rank_explore_v1.csv"); rng = np.random.default_rng(R.SEED); seeds = R.seed_draws(rng)
    s3, r = R.Pool(d[d.pool == "S3"], ["partner", "episode"], how="within"), R.Pool(d[d.pool == "R"], ["partner", "episode"], how="partners"); w, wr = s3.draws(rng), r.draws(rng)
    S = {"R": r.scores(seeds, wr), "fast": s3.scores(seeds, w, R.PARTS["fast"]), "slow": s3.scores(seeds, w, R.PARTS["slow"])}
    for x in S.values(): x["two"] = (x["random1"] + x["random3"]) / 2
    return S


def sign(x, i, j):
    """+1 / -1 when method i is clearly better / worse than j, else 0."""
    lo, hi = np.percentile(x[1:, i] - x[1:, j], [2.5, 97.5]); return int(lo > 0) - int(hi < 0)


if __name__ == "__main__":
    S = load(); pairs = list(itertools.combinations(range(7), 2))
    for where in ("all", "two", *L):
        print(f"\n=== {where}")
        for p in S:
            x = S[p][where]; k = rankdata(-x[0].round(9)); o = np.argsort(k, kind="stable")
            top = o[0]; not_worse = [N[M[j]] for j in range(7) if j != top and sign(x, top, j) == 0]; last = o[-1]; tied = [N[M[j]] for j in range(7) if j != last and sign(x, j, last) == 0]
            print(f"  {p:5s}" + "  ".join(f"{N[M[i]]} {x[0, i]:.1f} ({k[i]:g})" for i in o) + f"   | not told apart from the first: {', '.join(not_worse) or 'none'}; from the last: {', '.join(tied) or 'none'}; pairs told apart {sum(sign(x, i, j) != 0 for i, j in pairs)}/21")
        for a, b in (("fast", "slow"), ("R", "fast")):
            f = [f"{N[M[i]]}-{N[M[j]]}" for i, j in pairs if sign(S[a][where], i, j) * sign(S[b][where], i, j) < 0]; t, lo, hi = R.ci(R.tau_b(S[a][where], S[b][where]))
            print(f"  {a} against {b}: tau {t:.2f} [{lo:.2f}, {hi:.2f}]; clear order reversed for: {', '.join(f) or 'none'}")
    print("\n=== score kept (slow / fast)")
    for where in ("all", "two"):
        q = S["slow"][where] / S["fast"][where]
        print(f"  {where}: " + "  ".join("{} {:.1%} [{:.1%}, {:.1%}]".format(N[M[i]], *R.ci(q[:, i])) for i in np.argsort(-q[0])) + " | clear differences: " + ", ".join(f"{N[M[i]]} {'>' if sign(q, i, j) > 0 else '<'} {N[M[j]]}" for i, j in pairs if sign(q, i, j)))
