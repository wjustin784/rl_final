"""EXPLORATORY, post-hoc, report only: do the pools order the methods as REAL people did in ZSC-Eval's human study?

  python -W ignore -m s3.v2.rank_people

People: ZSC-Eval, Table 2 (145 valid participants, 400 steps per round): ranks of five methods by the score with people, on the two maps it reports.
TrajeDi and E3T are not in that table. FCP, MEP, HSP and COLE were trained with smaller populations than ours, so they are the same methods but not
the same agents. Spearman over five methods is coarse: with five items a value has to reach 1.00 to be significant at 5% (two-sided).
"""
import io, subprocess
import numpy as np, pandas as pd
from scipy.stats import rankdata
from s3.v2 import rank_report as R
from s3.v2.rank import METHODS

PEOPLE = {"random1": dict(hsp=3, mep=1, fcp=2, cole=4, sp=5), "random3": dict(hsp=1, mep=3, fcp=2, cole=4, sp=5)}
FIVE = [m for m in METHODS if m in PEOPLE["random1"]]; AT = [list(METHODS).index(m) for m in FIVE]


def spearman(scores, people):
    a = rankdata(-np.round(scores, 9), axis=-1); a = a - a.mean(-1, keepdims=True); b = np.array(people, float); b = b - b.mean()
    return (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum())


if __name__ == "__main__":
    assert np.isclose(spearman(np.array([-2., -1, -3, -4, -5]), [3, 1, 2, 4, 5]), .9), "Table 2, Coord. Ring: ZSC-Eval against people is 0.90"
    d = pd.read_csv("results/s3a_v2_rank_explore_v1.csv"); rng = np.random.default_rng(R.SEED); seeds = R.seed_draws(rng); pub, _ = R.s2_scores(rng, seeds)
    new = pd.read_csv(io.BytesIO(subprocess.run(["git", "show", "refs/check/main:experiments/results/analysis/filtered_20261215/ranking/episodes.csv"], capture_output=True, check=True).stdout)); p5 = R.Pool(new[new.pool == "S5"], ["rep"])
    s3, r = R.Pool(d[d.pool == "S3"], ["partner", "episode"], how="within"), R.Pool(d[d.pool == "R"], ["partner", "episode"], how="partners"); w = s3.draws(rng)
    S = {"R": r.scores(seeds, r.draws(rng)), "S3-A": s3.scores(seeds, w), "S3-A slow": s3.scores(seeds, w, R.PARTS["slow"]), "S3-A fast": s3.scores(seeds, w, R.PARTS["fast"]), "S2": pub["S2"], "S5": pub["S5"], "S5 new": p5.scores(seeds, p5.draws(rng))}
    print("order of the five methods, best first (score)")
    for l, h in PEOPLE.items():
        print(f"{l}\n  {'real people':10} " + ", ".join(sorted(FIVE, key=h.get)))
        for p, s in S.items(): x = s[l][0, AT]; print(f"  {p:10}  " + ", ".join(f"{FIVE[i]} {x[i]:.0f}" for i in np.argsort(-x)))
    T = {p: {l: spearman(s[l][:, AT], [PEOPLE[l][m] for m in FIVE]) for l in PEOPLE} for p, s in S.items()}
    for p in T: T[p]["both maps"] = (T[p]["random1"] + T[p]["random3"]) / 2
    f = lambda x: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*R.ci(x))
    print("\nSpearman with the order of real people, 95% interval over checkpoints and games"); print(pd.DataFrame({p: {l: f(x) for l, x in t.items()} for p, t in T.items()}).T.to_string())
    print("\ndifference to R"); print(pd.DataFrame({p: {l: f(T[p][l] - T["R"][l]) for l in T[p]} for p in T if p != "R"}).T.to_string())
