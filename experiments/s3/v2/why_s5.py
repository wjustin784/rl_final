"""Post-hoc, report only: do the S3 conclusions hold with the S5 that the team retrained on 2026-12-15?

  python -W ignore -m s3.v2.why_s5

Reads the team's newer version from refs/check/main (git fetch --refmap= origin main:refs/check/main). Writes nothing.
"""
import io, itertools, subprocess
import numpy as np, pandas as pd
from s3.v2 import rank_report as R
from s3.v2.rank import METHODS
d = pd.read_csv("results/s3a_v2_rank_explore_v1.csv"); M = list(METHODS); L = R.LAYOUTS
rng = np.random.default_rng(R.SEED); seeds = R.seed_draws(rng); pub, old = R.s2_scores(rng, seeds)
new = pd.read_csv(io.BytesIO(subprocess.run(["git", "show", "refs/check/main:experiments/results/analysis/filtered_20261215/ranking/episodes.csv"], capture_output=True, check=True).stdout))
k = ["layout", "method", "ego_seed", "ego_pos", "rep", "pool"]
a, b = old.set_index(k).sort_index(), new.set_index(k).sort_index(); assert a.index.equals(b.index)
for p in ("R", "Stochastic", "Reactive", "S5"): print(p, "games with the same reward as on 12-14: %.1f%%" % (100 * (a.xs(p, level="pool").reward == b.xs(p, level="pool").reward).mean()))
s3, r = R.Pool(d[d.pool == "S3"], ["partner", "episode"], how="within"), R.Pool(d[d.pool == "R"], ["partner", "episode"], how="partners"); w, wr = s3.draws(rng), r.draws(rng)
P5 = R.Pool(new[new.pool == "S5"], ["rep"]); w5 = P5.draws(rng)
S = {"S3": s3.scores(seeds, w), "S3 slow": s3.scores(seeds, w, R.PARTS["slow"]), "S3 fast": s3.scores(seeds, w, R.PARTS["fast"]), "R": r.scores(seeds, wr), "S2": pub["S2"], "S5 old": pub["S5"], "S5 new": P5.scores(seeds, w5)}
f = "{:.2f} [{:.2f}, {:.2f}]"
from scipy.stats import rankdata
print("\nscores (rank), three maps averaged"); print(pd.DataFrame({k: [f"{x:.1f} ({q:g})" for x, q in zip(S[k]["all"][0], rankdata(-S[k]["all"][0]))] for k in ("R", "S3", "S3 slow", "S3 fast", "S5 old", "S5 new")}, index=M).to_string())
T = {(p, y): R.taus(S[p], S[y]) for p in ("S3", "S3 slow", "S3 fast", "R", "S2", "S5 old") for y in ("S5 old", "S5 new")}
for y in ("S5 old", "S5 new"):
    print(f"\ntau with {y}")
    for p in ("S3", "S3 slow", "S3 fast", "R", "S2") + (("S5 old",) if y == "S5 new" else ()): print(f"   {p:8s} " + "  ".join(f"{l} {f.format(*R.ci(T[p, y][l]))}" for l in (*L, "mean of maps", "all")))
    for p in ("S3", "S3 slow"): print(f"   {p} minus R: " + "  ".join(f"{l} {f.format(*R.ci(T[p, y][l] - T['R', y][l]))}" for l in ("mean of maps", "all")))
g = "{:+.1f} [{:+.1f}, {:+.1f}]"
for y in ("S5 old", "S5 new"):
    v = S[y]["all"]; o = np.argsort(-v[0]); print(f"\n{y}: order " + ", ".join(f"{M[i]} {v[0, i]:.1f}" for i in o)); print("   neighbours: " + "; ".join(f"{M[i]}-{M[j]} {g.format(*R.ci(v[:, i] - v[:, j]))}" for i, j in zip(o, o[1:])) + f"; first-fourth {g.format(*R.ci(v[:, o[0]] - v[:, o[3]]))}")
print("\nclear reversals (both pools separate the pair, opposite order)")
for y in ("S5 old", "S5 new"):
    for p in ("S3", "R"):
        for l in (*L, "all"):
            c = {q: [R.ci(S[q][l][:, i] - S[q][l][:, j]) for i, j in itertools.combinations(range(7), 2)] for q in (p, y)}
            z = [(M[i], M[j]) for (i, j), u, t in zip(itertools.combinations(range(7), 2), c[p], c[y]) if u[1] * u[2] > 0 and t[1] * t[2] > 0 and u[0] * t[0] < 0]
            if z: print(f"   {p} against {y}, {l}: {z}")
