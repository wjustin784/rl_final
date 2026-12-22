"""Post-hoc, report only: on speed, is S3 closer to humans than R, also for humans S3 was not tuned on?

Speed = m as a multiple of a fast reference on the same map (strong third of the humans in the set; normal partner with
the same ego). Humans: player x game, groups from odd subtasks, values from even ones. Agents: three games per unit,
the same length of play. Distance = Wasserstein distance between the two sets of values (the distance S2 uses).

Part 1  the real split: the calibration half (S3 was tuned on it), the validation half (it was not), all pairs.
        Uncertainty: the human pairs are resampled, groups and reference are recomputed; the agent games are kept.
Part 2  is the validation half just an unlucky draw? Split the 19 pairs at random many times; every time tune slow_both
        on ten pairs (its speeds are rescaled to the weak / strong ratio of those ten) and compare on the other nine.
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W
from s3.h3a import LAYOUTS, subtask_table, unit_table
from s3.split import load_split
from s3.validate import agent_units
B, SPLITS = 2000, 2000
SLOW = [f"slow_{k}_s{i}" for k in ("onion", "both") for i in (1, 2, 3)]
TUNED_TO = 0.5607  # what slow_both_s2 was set to (pool.json)


def agents(csv, ego=None):
    d = agent_units(pd.read_csv(csv)); d = d if ego is None else d[d.ego == ego]
    d = d.dropna(subset=["log_m"]); n = d[d.partner == "normal_partner"].groupby("layout").log_m.mean()
    return d.assign(v=np.exp(d.log_m - d.layout.map(n)))[["layout", "partner", "v"]]


def targets(x):
    """{map: (slow third, everyone)} as multiples of the strong third."""
    out = {}
    for l in LAYOUTS:
        s = x[x.layout == l].sort_values("group_LT", kind="stable").log_m.values; k = len(s) // 3
        s = np.exp(s - s[-k:].mean()); out[l] = (s[:k], s)
    return out


def dist(t, pool, who):
    d = [W(t[l][who], pool[l]) for l in LAYOUTS]
    return np.array(d + [np.mean(d)])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    u = unit_table(subtask_table())[["layout", "trial", "pair", "pid", "group_LT", "log_m"]]; cal, val = load_split()
    R, S = agents("results/s3a_h3b_v1.csv"), agents("results/s3a_h3c_v1.csv", "normal_partner"); R = R[R.partner != "normal_partner"]
    take = lambda d, names=None: {l: d[(d.layout == l) & (d.partner.isin(names) if names else True)].v.values for l in LAYOUTS}
    add = lambda a, b, n=1000: {l: np.concatenate([np.quantile(a[l], (np.arange(2 * n) + .5) / (2 * n)), np.quantile(b[l], (np.arange(n) + .5) / n)]) for l in LAYOUTS}
    r, both = take(R), take(S, SLOW[3:])
    pools = {"R": r, "S3 slow (6)": take(S, SLOW), "S3 slow_both (3)": both, "S3 lightest level": take(S, [SLOW[0], SLOW[3]]),
             "S3 middle level": take(S, [SLOW[1], SLOW[4]]), "S3 slowest level": take(S, [SLOW[2], SLOW[5]]), "2/3 R + 1/3 S3 slow (6)": add(r, take(S, SLOW))}
    print("pool means on speed     " + "  ".join(LAYOUTS))
    for n, p in pools.items():
        print(f"   {n:28s}" + "  ".join(f"{np.exp(np.log(p[l]).mean()):.2f}" for l in LAYOUTS))
    every = sorted(cal) + sorted(val); by = {p: u[u.pair == p] for p in every}
    for title, pairs in (("calibration half (S3 was tuned on it)", sorted(cal)), ("VALIDATION half (S3 was not tuned on it)", sorted(val)), ("all pairs", every)):
        t = targets(u[u.pair.isin(pairs)])
        bs = [targets(pd.concat([by[pairs[i]] for i in rng.integers(0, len(pairs), len(pairs))])) for _ in range(B)]
        print(f"\n######## {title}: {len(pairs)} pairs; slow third / fast third " + "  ".join(f"{l} {np.exp(np.log(t[l][0]).mean()):.2f}" for l in LAYOUTS))
        for who, name in ((0, "the slow third"), (1, "everyone")):
            br = np.array([dist(b, r, who) for b in bs])
            print(f"  distance to {name:15s}" + " " * 12 + "  ".join(LAYOUTS) + "  average | share of resamples closer than R (per map, average)")
            for n, p in pools.items():
                line = f"     {n:30s}" + "  ".join(f"{v:7.3f}" for v in dist(t, p, who))
                if n != "R":
                    b = np.array([dist(q, p, who) for q in bs]); line += "   | " + "  ".join(f"{v:4.0%}" for v in (b < br).mean(0))
                print(line)

    print(f"\n######## Part 2: {SPLITS} random splits, tune slow_both on 10 pairs, compare on the other 9")
    rows = []
    for _ in range(SPLITS):
        o = rng.permutation(len(every)); a, b = [pd.concat([by[every[i]] for i in s]) for s in (o[:10], o[10:])]
        ta, tb = targets(a), targets(b)
        rho = np.exp(np.mean([np.log(ta[l][0]).mean() for l in LAYOUTS])); f = rho / TUNED_TO
        s = {l: np.minimum(both[l] * f, 1) for l in LAYOUTS}
        held = np.exp(np.mean([np.log(tb[l][0]).mean() for l in LAYOUTS]))
        rows.append([rho, held, *(dist(tb, s, 0) < dist(tb, r, 0)), dist(tb, s, 0)[-1], dist(tb, r, 0)[-1], *(dist(tb, add(r, s, 200), 1) < dist(tb, r, 1))])
    x = np.array(rows, float)
    print(f"   tuned to: median {np.median(x[:, 0]):.2f} [{np.percentile(x[:, 0], 2.5):.2f}, {np.percentile(x[:, 0], 97.5):.2f}]; slow / fast in the other nine: median {np.median(x[:, 1]):.2f} [{np.percentile(x[:, 1], 2.5):.2f}, {np.percentile(x[:, 1], 97.5):.2f}]")
    print("   S3 closer than R to the slow third of the other nine: " + "  ".join(f"{l} {v:.0%}" for l, v in zip(LAYOUTS + ["average"] if isinstance(LAYOUTS, list) else list(LAYOUTS) + ["average"], x[:, 2:6].mean(0))))
    print(f"   distance, median over splits: S3 {np.median(x[:, 6]):.3f}, R {np.median(x[:, 7]):.3f}")
    print("   2/3 R + 1/3 S3 closer than R alone to everyone in the other nine: " + "  ".join(f"{v:.0%}" for v in x[:, 8:12].mean(0)))
    real = np.exp(np.mean([np.log(targets(u[u.pair.isin(val)])[l][0]).mean() for l in LAYOUTS]))
    print(f"   the real validation half has slow / fast {real:.2f}: higher than in {(x[:, 1] < real).mean():.0%} of the splits")
