"""Post-hoc, report only (written after the exploratory ranking was read): what is behind the rank changes?

  python -W ignore -m s3.v2.why_rank
"""
import itertools
import numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata
from s3.v2 import rank_report as R
from s3.v2.rank import METHODS

d = pd.read_csv("results/s3a_v2_rank_explore_v1.csv"); assert len(d) == 23520 and not d.duplicated(["layout", "method", "ego_seed", "pool", "partner", "ego_pos", "episode"]).any()
d["part"] = d.partner.map({n: p for p, ns in R.PARTS.items() for n in ns}); M = list(METHODS); L = R.LAYOUTS
pd.set_option("display.width", 200)

print("1. plain group means, without the code of rank_report (scores averaged over maps)")
mean = lambda x: x.groupby(["method", "layout"]).reward.mean().unstack()
t = pd.DataFrame({"R": mean(d[d.pool == "R"]).mean(axis=1), "S3": mean(d[d.pool == "S3"]).mean(axis=1), **{p: mean(d[d.part == p]).mean(axis=1) for p in R.PARTS}}).loc[M]
print(t.round(1).assign(**{f"rank {c}": rankdata(-t[c]).round(1) for c in t}).to_string())
print("   tau S3-R {:.2f}, slow-fast {:.2f}, fast-R {:.2f}, slow-R {:.2f}".format(*(kendalltau(t[a], t[b])[0] for a, b in (("S3", "R"), ("slow", "fast"), ("fast", "R"), ("slow", "R")))))

print("\n2. every partner on its own: rank of each method (1 = best), scores averaged over maps")
g = d[d.pool == "S3"].groupby(["partner", "method", "layout"]).reward.mean().unstack().mean(axis=1).unstack("method")[M]
print(g.rank(axis=1, ascending=False).astype(float).to_string()); print("   E3T minus the best other method:", (g.e3t - g.drop(columns="e3t").max(axis=1)).round(1).to_dict())

rng = np.random.default_rng(R.SEED); seeds = R.seed_draws(rng); pub, _ = R.s2_scores(rng, seeds)
s3, r = R.Pool(d[d.pool == "S3"], ["partner", "episode"], how="within"), R.Pool(d[d.pool == "R"], ["partner", "episode"], how="partners"); w, wr = s3.draws(rng), r.draws(rng)
S = {p: s3.scores(seeds, w, n) for p, n in R.PARTS.items()}; S["S3"], S["R"] = s3.scores(seeds, w), r.scores(seeds, wr)
two = lambda x: (x["random1"] + x["random3"]) / 2; f = "{:+.3f} [{:+.3f}, {:+.3f}]"
print("\n3. score kept with slow partners (slow / fast third); the two maps that passed 7.3, then all three")
for name, at in (("random1 + random3", two), ("three maps", lambda x: x["all"])):
    k = at(S["slow"]) / at(S["fast"]); print(f"   {name}: " + "  ".join(f"{m} {R.ci(k[:, i])[0]:.3f} [{R.ci(k[:, i])[1]:.3f}, {R.ci(k[:, i])[2]:.3f}]" for i, m in enumerate(M)))
    print("      clear differences: " + ("; ".join(f"{M[i]} - {M[j]} {f.format(*c)}" for i, j in itertools.combinations(range(7), 2) for c in [R.ci(k[:, i] - k[:, j])] if c[1] * c[2] > 0) or "none"))

print("\n4. tau on random1 + random3 only (scores averaged over the two maps)")
for a, b in (("S3", "R"), ("slow", "R"), ("fast", "R"), ("slow", "fast")): print(f"   {a} vs {b}: " + "{:.2f} [{:.2f}, {:.2f}]".format(*R.ci(R.tau_b(two(S[a]), two(S[b])))))
for a in ("S3", "slow", "fast", "R"): print(f"   {a} vs S5: " + "{:.2f} [{:.2f}, {:.2f}]".format(*R.ci(R.tau_b(two(S[a]), two(pub["S5"])))))

print("\n5. S3 as an addition to R: tau with S5 for R, and for R mixed with the slow third of S3 (2/3 : 1/3) and with all of S3 (1/2 : 1/2)")
mix = {"R": S["R"], "R + slow": {l: S["R"][l] * 2 / 3 + S["slow"][l] / 3 for l in (*L, "all")}, "R + S3": {l: (S["R"][l] + S["S3"][l]) / 2 for l in (*L, "all")}}; T = {k: R.taus(v, pub["S5"]) for k, v in mix.items()}
for k in T: print(f"   {k:9s}" + "  ".join(f"{l} " + "{:.2f} [{:.2f}, {:.2f}]".format(*R.ci(T[k][l])) for l in (*L, "mean of maps", "all")))
for k in ("R + slow", "R + S3"): print(f"   {k} minus R: " + "  ".join(f"{l} " + "{:+.2f} [{:+.2f}, {:+.2f}]".format(*R.ci(T[k][l] - T["R"][l])) for l in ("mean of maps", "all")))

print("\n6. games without progress for 50+ steps"); print((d.assign(stuck=d.max_gap >= 50).groupby(["pool", "method"]).stuck.mean().unstack()[M] * 100).round(1).to_string())

print("\n7. does the lead of E3T grow when the partner slows? points, three maps averaged")
i = M.index("e3t"); one = {p: s3.scores(seeds, w, [p])["all"] for p in ("near_1000", "near_0491")}
for name, o in (("MEP", [M.index("mep")]), ("the mean of FCP, MEP, HSP, TrajeDi and COLE", [M.index(m) for m in ("fcp", "mep", "hsp", "traj", "cole")])):
    x = {p: v[:, i] - v[:, o].mean(1) for p, v in one.items()}; g1 = "{:+.1f} [{:+.1f}, {:+.1f}]"
    print(f"   E3T minus {name}: p = 1 {g1.format(*R.ci(x['near_1000']))}, p = 0.491 {g1.format(*R.ci(x['near_0491']))}, growth {g1.format(*R.ci(x['near_0491'] - x['near_1000']))}")
print("   S3 vs the R that S2 published: tau " + "{:.2f} [{:.2f}, {:.2f}]".format(*R.ci(R.tau_b(S["S3"]["all"], pub["R"]["all"]))))

print("\n8. the same growth per map, and on the two maps that passed 7.3 (points)")
for l, at in (*((l, lambda x, l=l: x[l]) for l in L), ("random1 + random3", two)):
    x = {p: at(s3.scores(seeds, w, [p])) for p in ("near_1000", "near_0491")}
    print(f"   {l:18s}" + "; ".join(f"E3T - {name}: p = 1 {g1.format(*R.ci(a))}, p = 0.491 {g1.format(*R.ci(b))}, growth {g1.format(*R.ci(b - a))}"
          for name, o in (("MEP", [M.index("mep")]), ("mean of five", [M.index(m) for m in ("fcp", "mep", "hsp", "traj", "cole")])) for a, b in [[x[p][:, i] - x[p][:, o].mean(1) for p in ("near_1000", "near_0491")]]))

print("\n9. against S5: which pairs of methods are in the opposite order, and does S5 itself separate them? (* = yes)")
for l, at in (("three maps", lambda x: x["all"]), *((l, lambda x, l=l: x[l]) for l in L)):
    v = {"S5": at(pub["S5"]), "S3": at(S["S3"]), "R": at(S["R"])}; P = list(itertools.combinations(range(7), 2))
    est = {k: {p: np.sign(x[0, p[0]] - x[0, p[1]]) for p in P} for k, x in v.items()}; sep = {k: {p: est[k][p] * (c[1] * c[2] > 0) for p in P for c in [R.ci(x[:, p[0]] - x[:, p[1]])]} for k, x in v.items()}
    for k in ("S3", "R"):
        print(f"   {l:10s} {k:2s}: opposite " + ", ".join(f"{M[i]}-{M[j]}" + "*" * bool(sep["S5"][i, j]) for i, j in P if est[k][i, j] * est["S5"][i, j] < 0) + "; separated by both and opposite: " + (", ".join(f"{M[i]}-{M[j]}" for i, j in P if sep[k][i, j] * sep["S5"][i, j] < 0) or "none"))
print("   S5, three maps: " + ", ".join(f"{M[i]} {pub['S5']['all'][0, i]:.1f}" for i in np.argsort(-pub["S5"]["all"][0])) + "; first minus fourth (FCP - E3T) " + g1.format(*R.ci(pub["S5"]["all"][:, M.index("fcp")] - pub["S5"]["all"][:, M.index("e3t")])))
