"""Split the people at random again and again: do speed and path come out the same in every group? (post-hoc, report only, writes nothing)

  python -W ignore -m s3.v2.human_splits

A value is one player in one game (all kept standard subtasks, at least three). The unit that is split is the pair: two people always play together,
and the same pair plays up to three maps, so their games are not independent. Values are logs with the mean of their map removed; a gap of .10 is about 10%.
1. 2 to 6 random groups, 4,000 splits each: the gap between the highest and the lowest group, and how often a test sees a difference between groups.
   Controls: a made-up metric (one random number per person, drawn again for every split) has to pass as well as a real one; weak against strong people has to fail.
   Thirds at random go through the same code as the weak and the strong third, so the two gaps can be compared.
2. The number the project uses is not the average but weak / strong. How stable is that one?
3. What random groups cannot show: does the metric say the same about the same person twice, and does it go with the score of the game?
"""
import zlib
import numpy as np, pandas as pd
from scipy.stats import ks_2samp, rankdata
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, contrast, subtask_table, unit_table
from s3.replay import load_games

RNG = np.random.default_rng(zlib.crc32(b"S3-v2-human-splits")); KEY = ["layout", "trial", "pair", "pid"]; N = 4000
NAME = {"log_m": "speed", "log_LM": "path", "fake": "made-up"}
pct = lambda x: f"{100 * (np.exp(x) - 1):.0f}%"


def groups(pairs, k):
    """{pair: group}, k groups whose numbers of pairs differ by at most one."""
    g = np.arange(len(pairs)) % k; RNG.shuffle(g); return dict(zip(pairs, g))


def people(v, col):
    """One value per person: the average over the maps that person played."""
    return v.groupby(["pair", "pid"])[col].mean().reset_index()


if __name__ == "__main__":
    sub = subtask_table(); n = sub.groupby(KEY).size(); v = add_terms(sub.groupby(KEY)[COUNTS].sum())[n >= MIN_SUB].reset_index(); pairs = sorted(v.pair.unique())
    who = {p: RNG.normal() for p in sorted(v.pid.unique())}; v["fake"] = v.pid.map(who) * v.log_m.std()
    for c in NAME: v[c] = v[c] - v.groupby("layout")[c].transform("mean")
    games = [m for m, _ in load_games()]
    print(f"{len({p for m in games for p in m['pid']})} people in {len({tuple(sorted(m['pid'])) for m in games})} pairs, {len(games)} games, {2 * len(games)} players x games; with at least {MIN_SUB} subtasks: {len(v)} values of {v.pid.nunique()} people, {len(sub)} subtasks")
    print("spread between values (standard deviation, %): " + ", ".join(f"{NAME[c]} {100 * v[c].std():.0f}" for c in ("log_m", "log_LM")))

    print("\n1. random groups of pairs"); P = {c: people(v, c) for c in NAME}
    for c in NAME:
        print(f"  {NAME[c]}")
        for k in (2, 3, 4, 5, 6):
            gap, seen, tests = [], 0, 0
            for s in range(N):
                if c == "fake": v[c] = v.pid.map({p: RNG.normal() * v.log_m.std() for p in who}); v[c] -= v.groupby("layout")[c].transform("mean"); P[c] = people(v, c) if s < 1000 else P[c]
                g = groups(pairs, k); x = v[c].to_numpy(); lab = v.pair.map(g).to_numpy(); m = [x[lab == j].mean() for j in range(k)]; gap.append(max(m) - min(m))
                if s < 1000:
                    y = P[c][c].to_numpy(); lp = P[c].pair.map(g).to_numpy(); seen += ks_2samp(y[lp == 0], y[lp == 1]).pvalue < .05; tests += 1
            print(f"    {k} groups of {len(pairs) // k}-{-(-len(pairs) // k)} pairs: highest against lowest group, typical {pct(np.median(gap))}, 95% of the splits under {pct(np.quantile(gap, .95))} | two groups look different (KS test on people, 5% level) in {seen / tests:.1%} of 1,000 splits")
    print("  for comparison, thirds on purpose (weak / strong by overall efficiency, odd / even subtasks) against thirds at random (pairs in random order, 4,000 times):")
    u = unit_table(sub); cols = ["log_m", "log_LM"]; one = contrast(u, cols, np.ones((1, len(u)))); null = {c: [] for c in cols}
    for _ in range(N):
        t = contrast(u.assign(group_LT=u.pair.map(dict(zip(pairs, RNG.permutation(len(pairs))))) + RNG.random(len(u)) / 2), cols, np.ones((1, len(u))))
        for c in cols: null[c].append(t[c][0, -1])
    for c in cols:
        x, z = one[c][0, -1], np.array(null[c]); print(f"    {NAME[c]}: weak / strong {np.exp(x):.2f}, that is, strong is {pct(-x)} higher | thirds at random: {np.exp(np.quantile(z, .025)):.2f} to {np.exp(np.quantile(z, .975)):.2f} (95%), typical gap {pct(np.median(np.abs(z)))}; a gap this large in {np.mean(np.abs(z) >= abs(x)):.2%} of them")

    print("\n2. weak / strong inside each random half")
    for c in ("log_m", "log_LM"):
        d, r = [], []
        for _ in range(N // 2):
            g = groups(pairs, 2); a = [u[u.pair.map(g) == j].reset_index(drop=True) for j in (0, 1)]; q = [contrast(x, [c], np.ones((1, len(x))))[c][0, -1] for x in a]; d.append(abs(q[0] - q[1])); r += q
        print(f"  {NAME[c]}: all people {np.exp(one[c][0, -1]):.2f}; a random half gives {np.exp(np.nanquantile(r, .025)):.2f} to {np.exp(np.nanquantile(r, .975)):.2f} (95%); gap between the two halves typical {np.exp(np.nanmedian(d)):.2f}x, 95% under {np.exp(np.nanquantile(d, .95)):.2f}x"
              + (f"; version 1 had 0.54 against 0.72 = {.72 / .54:.2f}x, as large or larger in {np.nanmean(np.array(d) >= np.log(.72 / .54)):.0%} of the splits" if c == "log_m" else ""))

    print("\n3a. the same person twice: the subtasks of one game are dealt at random into two halves (500 times), rank correlation over people inside a map")
    S = sub.merge(v[KEY], on=KEY); code = S.groupby(KEY).ngroup().to_numpy(); C = S[COUNTS].to_numpy(float); lay = S.groupby(KEY).layout.first().to_numpy(); side = (S.side == "O").to_numpy(); G = code.max() + 1
    res = {c: [] for c in ("log_m", "log_LM", "log_LT")}
    for _ in range(500):
        order = np.lexsort((RNG.random(len(S)), side, code)); half = np.empty(len(S), int); start = np.r_[True, code[order][1:] != code[order][:-1]]; pos = np.arange(len(S)) - np.maximum.accumulate(np.where(start, np.arange(len(S)), 0)); half[order] = (pos + RNG.integers(0, 2, G)[code[order]]) % 2
        t = [add_terms(pd.DataFrame({k: np.bincount(code[half == j], C[half == j, i], G) for i, k in enumerate(COUNTS)})) for j in (0, 1)]
        for c in res: res[c].append(np.mean([np.corrcoef(rankdata(t[0][c][lay == l]), rankdata(t[1][c][lay == l]))[0, 1] for l in LAYOUTS]))
    for c, x in res.items():
        r = np.nanmean(x); print(f"   {NAME.get(c, 'overall efficiency'):19} half against half r = {r:.2f}; for the whole game (Spearman-Brown) {2 * r / (1 + r):.2f}")

    print("\n3b. does it go with the score? one row per game: the average of the two players against soups per 400 steps, inside a map")
    import gzip, csv
    soups = {}
    with gzip.open("data/hh2019.csv.gz", "rt") as fh:
        for row in csv.DictReader(fh): t = int(row["trial_id"]); a = soups.setdefault(t, [0, 0]); a[0] += float(row["reward"]) / 5; a[1] += 1
    g = v.groupby(["layout", "trial", "pair"])[["log_m", "log_LM"]].mean().reset_index(); g["s"] = [400 * soups[t][0] / soups[t][1] for t in g.trial]
    z = lambda c: g.groupby("layout")[c].transform(lambda x: (x.rank() - x.rank().mean()) / x.rank().std()); Z = pd.DataFrame({c: z(c) for c in ("log_m", "log_LM", "s")})
    boot = []
    for b in range(2001):
        w = np.ones(len(g)) if b == 0 else g.pair.map(dict(zip(pairs, RNG.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)))))).to_numpy(float); R = np.cov(np.c_[Z.log_m, Z.log_LM, Z.s].T, aweights=w)
        sd = np.sqrt(np.diag(R)); R = R / np.outer(sd, sd); boot.append([R[0, 2], R[1, 2], R[0, 1], *np.linalg.solve(R[:2, :2], R[:2, 2])])
    boot = np.array(boot)
    for i, name in enumerate(("speed with score", "path with score", "speed with path", "speed with score, path held fixed (weight)", "path with score, speed held fixed (weight)")): print(f"   {name:44} {boot[0, i]:+.2f} [{np.quantile(boot[1:, i], .025):+.2f}, {np.quantile(boot[1:, i], .975):+.2f}]   ({len(g)} games)")
