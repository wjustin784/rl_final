"""Analysis of the EXPLORATORY ranking (S3_METRICS.md 7.5). Written and tested on S2's published games before any S3 score was read.

  python -W ignore -m s3.v2.rank_report --test                                  must reproduce S2's published scores and tau
  python -W ignore -m s3.v2.rank_report results/s3a_v2_rank_explore_v1.csv

Bootstrap as in S2's ranking: the five checkpoints of each method (shared by all pools and maps) and the games of each map.
R: whole partners are resampled. S3: the partners are designed, so only the games within each partner are resampled.
"""
import hashlib, io, itertools, json, subprocess, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata
from s3.v2.rank import METHODS

LAYOUTS, B, SEED = ("random1", "random3", "unident_s"), 5000, zlib.crc32(b"S3-v2-rank-explore-v1")
S2 = "origin/main:experiments/results/step4_20261214/ranking/"
S2_SHA = "d6bc66d98f1cc87f3bf01aad4c013acb4f43e95f3dd713bedf6c8a8fcf6dc825"
PARTS = {"slow": ("near_0491", "near_0611", "near_0730"), "middle": ("near_0785", "near_0838", "near_0887"), "fast": ("near_0947", "near_1000")}
OUT = Path("results/analysis/s3a_v2")


def published(name):
    return subprocess.check_output(["git", "show", S2 + name])


def tau_b(x, y):
    """Kendall tau-b along the last axis."""
    i, j = np.triu_indices(x.shape[-1], 1); a, b = np.sign(x[..., i] - x[..., j]), np.sign(y[..., i] - y[..., j])
    with np.errstate(invalid="ignore"):
        return (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))


class Pool:
    """Y[map]: value per (method, checkpoint, game), the two seats averaged. tag[map]: the partner of each game."""

    def __init__(self, d, game, value="reward", how="games"):
        self.Y, self.tag, self.how = {}, {}, how
        for l in LAYOUTS:
            g = d[d.layout == l]; t = g.assign(v=g[value]).pivot_table(index=game, columns=["method", "ego_seed", "ego_pos"], values="v", aggfunc="first")
            assert t.notna().all().all() and t.shape[1] == len(METHODS) * 10, (l, t.shape)
            self.Y[l] = np.stack([np.stack([t[(m, s)].mean(axis=1).to_numpy() for s in range(1, 6)]) for m in METHODS])
            self.tag[l] = np.array([k[0] for k in t.index]) if len(game) == 2 else np.arange(len(t))

    def draws(self, rng):
        """Times each game is used, per resample and map. Entry 0 uses every game once."""
        out = {}
        for l in LAYOUTS:
            tag = self.tag[l]; names = np.unique(tag); w = np.zeros((B + 1, len(tag))); w[0] = 1
            if self.how == "partners":
                c = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), B); w[1:] = c[:, np.searchsorted(names, tag)]
            else:
                for n in (names if self.how == "within" else [None]):
                    k = np.flatnonzero(tag == n) if n is not None else np.arange(len(tag)); w[1:, k] = rng.multinomial(len(k), np.full(len(k), 1 / len(k)), B)
            out[l] = w
        return out

    def scores(self, seeds, draws, keep=None):
        """[map][resample, method]; keep = only these partners."""
        out = {}
        for l in LAYOUTS:
            on = np.ones(len(self.tag[l]), bool) if keep is None else np.isin(self.tag[l], keep); w = draws[l][:, on]
            out[l] = np.einsum("msr,bms,br->bm", self.Y[l][:, :, on], seeds, w, optimize=True) / (5 * w.sum(1, keepdims=True))
        out["all"] = np.mean([out[l] for l in LAYOUTS], 0)
        return out


def seed_draws(rng):
    w = np.ones((B + 1, len(METHODS), 5)); w[1:] = rng.multinomial(5, np.full(5, .2), (B, len(METHODS))); return w


def ci(x):
    lo, hi = np.nanpercentile(x[1:], [2.5, 97.5]); return float(x[0]), float(lo), float(hi)


def taus(a, b):
    """{map: tau, 'mean of maps', 'all' = scores averaged over maps first}, each an array over resamples."""
    t = {l: tau_b(a[l], b[l]) for l in (*LAYOUTS, "all")}; t["mean of maps"] = np.mean([t[l] for l in LAYOUTS], 0); return t


def s2_scores(rng, seeds):
    raw = published("episodes.csv"); assert hashlib.sha256(raw).hexdigest() == S2_SHA
    d = pd.read_csv(io.BytesIO(raw)); P = {p: Pool(d[d.pool == p], ["rep"]) for p in ("R", "Stochastic", "Reactive", "S5")}
    w = P["R"].draws(rng); S = {p: x.scores(seeds, w) for p, x in P.items()}      # games are paired across their pools
    S["S2"] = {l: (S["Stochastic"][l] + S["Reactive"][l]) / 2 for l in S["R"]}
    return S, d


def test():
    rng = np.random.default_rng(SEED); S, _ = s2_scores(rng, seed_draws(rng))
    m = pd.read_csv(io.BytesIO(published("method_scores.csv"))); al = pd.read_csv(io.BytesIO(published("alignment.csv"))); ag = pd.read_csv(io.BytesIO(published("aggregation_sensitivity.csv"))).set_index("pool")
    key = lambda l: "all" if l == "all_equal" else l
    d = [abs(S[r.pool][key(r.layout)][0, METHODS.index(r.method)] - r.score) for r in m.itertuples()]
    k = [abs(rankdata(-S[r.pool][key(r.layout)][0].round(9))[METHODS.index(r.method)] - r.rank) for r in m.itertuples()]
    e = [abs(x - y) for r in m.itertuples() for x, y in zip(ci(S[r.pool][key(r.layout)][:, METHODS.index(r.method)])[1:], (r.score_low, r.score_high))]
    print(f"scores: {len(d)} values, largest difference {max(d):.2e}; ranks: largest difference {max(k)}; score intervals: median difference {np.median(e):.2f}, largest {max(e):.2f} points")
    T = {p: {q: taus(S[p], S[q]) for q in ("S5", "R")} for p in ("R", "Stochastic", "Reactive", "S2")}; rows = []
    for r in al[al.pool != "S5"].itertuples():
        for q, pub in (("S5", (r.tau_s5, r.tau_s5_low, r.tau_s5_high)), ("R", (r.tau_R, r.tau_R_low, r.tau_R_high))):
            rows.append(dict(map=key(r.layout), pool=r.pool, versus=q, **dict(zip(("mine", "lo", "hi"), ci(T[r.pool][q][key(r.layout)]))), **dict(zip(("published", "plo", "phi"), pub))))
    t = pd.DataFrame(rows); print(t.round(3).to_string(index=False))
    print(f"tau: largest difference of the estimates {(t.mine - t.published).abs().max():.2e}, of the interval ends {max((t.lo - t.plo).abs().max(), (t.hi - t.phi).abs().max()):.3f}")
    for p in ("R", "Stochastic", "Reactive", "S2"):
        print(f"mean of maps, {p} vs S5: mine {ci(T[p]['S5']['mean of maps'])}, published {tuple(ag.loc[p, ['mean_layout_tau', 'mean_layout_tau_low', 'mean_layout_tau_high']])}")
    x = np.random.default_rng(0).integers(0, 5, (200, 2, 7)).astype(float); print("tau-b equals scipy:", np.allclose(tau_b(x[:, 0], x[:, 1]), [kendalltau(a, b)[0] for a, b in x], equal_nan=True))


def noise_R(P, k, rng, n=2000):
    """tau between the rankings from two disjoint random sets of k partners of R: how much the choice of partners alone matters."""
    out = {l: [] for l in (*LAYOUTS, "all", "mean of maps")}
    M = {l: np.stack([P.Y[l][:, :, P.tag[l] == t].mean((1, 2)) for t in np.unique(P.tag[l])], 1) for l in LAYOUTS}
    for _ in range(n):
        s = {l: rng.permutation(20) for l in LAYOUTS}; a, b = ({l: M[l][:, s[l][c]].mean(1) for l in LAYOUTS} for c in (slice(0, k), slice(k, 2 * k)))
        for x in (a, b): x["all"] = np.mean([x[l] for l in LAYOUTS], 0)
        t = {l: tau_b(a[l], b[l]) for l in (*LAYOUTS, "all")}; t["mean of maps"] = np.mean([t[l] for l in LAYOUTS])
        for l in out: out[l].append(t[l])
    return {l: (float(np.median(v)), float(np.percentile(v, 5))) for l, v in out.items()}


def noise_games(P, keep, rng, n=2000):
    """tau between two random halves of the games with the same partners: how much the games alone matter."""
    out = {l: [] for l in (*LAYOUTS, "all", "mean of maps")}
    for _ in range(n):
        a, b = {}, {}
        for l in LAYOUTS:
            half = [[], []]
            for t in keep:
                i = rng.permutation(np.flatnonzero(P.tag[l] == t)); half[0] += list(i[:len(i) // 2]); half[1] += list(i[len(i) // 2:])
            a[l], b[l] = (P.Y[l][:, :, h].mean((1, 2)) for h in half)
        for x in (a, b): x["all"] = np.mean([x[l] for l in LAYOUTS], 0)
        t = {l: tau_b(a[l], b[l]) for l in (*LAYOUTS, "all")}; t["mean of maps"] = np.mean([t[l] for l in LAYOUTS])
        for l in out: out[l].append(t[l])
    return {l: (float(np.median(v)), float(np.percentile(v, 5))) for l, v in out.items()}


def main(csv):
    d = pd.read_csv(csv); d["work"] = d.ego_PLACEMENT_IN_POT / 3 + d.ego_delivery; n = d.groupby(["pool", "layout", "method", "ego_seed", "ego_pos"]).size()
    assert len(n) == 2 * 3 * 7 * 5 * 2 and (n["S3"] == 72).all() and (n["R"] == 40).all(), "the run is not complete"
    rng = np.random.default_rng(SEED); seeds = seed_draws(rng); S, pub = s2_scores(rng, seeds); S["R (S2's games)"] = S.pop("R")
    s3, r, w = Pool(d[d.pool == "S3"], ["partner", "episode"], how="within"), Pool(d[d.pool == "R"], ["partner", "episode"], how="partners"), Pool(d[d.pool == "S3"], ["partner", "episode"], "work", "within")
    dr = s3.draws(rng); S["R"] = r.scores(seeds, r.draws(rng)); S["S3"] = s3.scores(seeds, dr); work = {}
    for part, names in PARTS.items():
        S[f"S3 {part}"] = s3.scores(seeds, dr, names); work[part] = w.scores(seeds, dr, names)
    pools = ["R", "R (S2's games)", "S3", "S3 slow", "S3 middle", "S3 fast", "Stochastic", "Reactive", "S2", "S5"]; where = (*LAYOUTS, "all"); OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)

    t = pd.DataFrame([dict(map=l, pool=p, method=m, score=ci(S[p][l][:, i])[0], lo=ci(S[p][l][:, i])[1], hi=ci(S[p][l][:, i])[2], rank=rankdata(-S[p][l][0].round(9))[i]) for l in where for p in pools for i, m in enumerate(METHODS)])
    t.to_csv(OUT / "rank_scores.csv", index=False)
    for l in where:
        print(f"\n=== {l}: score (rank)"); g = t[t.map == l].assign(x=lambda x: x.score.map("{:.1f}".format) + " (" + x["rank"].map("{:g}".format) + ")"); print(g.pivot(index="method", columns="pool", values="x").loc[list(METHODS), pools].to_string())

    pairs = [("S3", "R"), ("S3 slow", "R"), ("S3 middle", "R"), ("S3 fast", "R"), ("S3 slow", "S3 fast"), ("R", "R (S2's games)"), ("S3", "S5"), ("S3 slow", "S5"), ("S3 middle", "S5"), ("S3 fast", "S5"), ("R", "S5"), ("R (S2's games)", "S5"), ("S2", "S5")]
    T = {q: taus(S[q[0]], S[q[1]]) for q in pairs}; cols = (*LAYOUTS, "mean of maps", "all"); f = lambda x: "{:.2f} [{:.2f}, {:.2f}]".format(*ci(x))
    print("\n=== Kendall tau-b, 95% interval ('all' = scores averaged over maps first)"); print(pd.DataFrame({f"{a} vs {b}": {l: f(T[a, b][l]) for l in cols} for a, b in pairs}).T.to_string())
    rows = [dict(a=a, b=b, map=l, **dict(zip(("tau", "lo", "hi"), ci(T[a, b][l])))) for a, b in pairs for l in cols]
    noise = {"R, 9 against 9 other partners": noise_R(r, 9, rng), "R, 3 against 3 other partners": noise_R(r, 3, rng), "S3 fast, half of the games against the other half": noise_games(s3, PARTS["fast"], rng), "S3 slow, half of the games against the other half": noise_games(s3, PARTS["slow"], rng)}
    print("\n=== noise lines: median tau (5th percentile)"); print(pd.DataFrame({k: {l: "{:.2f} ({:.2f})".format(*v[l]) for l in cols} for k, v in noise.items()}).T.to_string())
    D = {f"tau({a}, S5) - tau({b}, S5)": {l: T[a, "S5"][l] - T[b, "S5"][l] for l in cols} for a, b in (("S3", "R"), ("S3 slow", "R"), ("S3 slow", "S3 fast"), ("S3", "R (S2's games)"))}
    print("\n=== closer to the human proxy S5?"); print(pd.DataFrame({k: {l: f(v[l]) for l in cols} for k, v in D.items()}).T.to_string())
    rows += [dict(a=k, b="", map=l, **dict(zip(("tau", "lo", "hi"), ci(v[l])))) for k, v in D.items() for l in cols]
    pd.DataFrame(rows).to_csv(OUT / "rank_tau.csv", index=False); (OUT / "rank_noise.json").write_text(json.dumps(noise, indent=1) + "\n")

    keep = {l: S["S3 slow"][l] / S["S3 fast"][l] for l in where}; more = {l: work["slow"][l] / work["fast"][l] for l in where}; g = "{:.3f} [{:.3f}, {:.3f}]"
    for name, x in (("score kept with slow partners (slow third / fast third)", keep), ("own workload with slow partners (slow third / fast third)", more)):
        print(f"\n=== {name}"); print(pd.DataFrame({l: {m: g.format(*ci(x[l][:, i])) for i, m in enumerate(METHODS)} for l in where}).to_string())
    pd.DataFrame([dict(what=k, map=l, method=m, **dict(zip(("est", "lo", "hi"), ci(x[l][:, i])))) for k, x in (("score_kept", keep), ("workload", more)) for l in where for i, m in enumerate(METHODS)]).to_csv(OUT / "rank_retention.csv", index=False)
    print("\n=== pairs of methods whose order reverses, with both differences clearly away from 0")
    for a, b in (("R", "S3"), ("R", "S3 slow"), ("S3 fast", "S3 slow")):
        for l in where:
            for i, j in itertools.combinations(range(7), 2):
                x, y = ci(S[a][l][:, i] - S[a][l][:, j]), ci(S[b][l][:, i] - S[b][l][:, j])
                if (x[1] > 0 and y[2] < 0) or (x[2] < 0 and y[1] > 0): print(f"   {l}: {METHODS[i]} - {METHODS[j]}: {a} {x[0]:+.1f} [{x[1]:.1f}, {x[2]:.1f}], {b} {y[0]:+.1f} [{y[1]:.1f}, {y[2]:.1f}]")
    print("\npartner script errors:", int(d[d.pool == "S3"].par_failed.sum()), "| games without progress for 50+ steps: S3 {:.1%}, R {:.1%}".format(*((d[d.pool == p].max_gap >= 50).mean() for p in ("S3", "R"))))


if __name__ == "__main__":
    test() if sys.argv[1] == "--test" else main(sys.argv[1])
