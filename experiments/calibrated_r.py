"""Human-calibrated R: re-weight ZSC-Eval's 20 R partners so that the pool's role-specialisation (SI)
distribution matches human players (Carroll 2019), then re-rank the 6 methods.

Weights: w >= 0, sum 1, minimising || sum_j w_j hist_j - hist_human ||^2 over SI bins (NNLS with a sum-to-one row).
Scores: hierarchical bootstrap as analyze.py, but partners are drawn with probability w (a random partner
from the human-calibrated population), paired across methods.

usage: python calibrated_r.py   (needs results/pilot_v1.csv and results/analysis/s2_roles/player_si.csv)
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import kendalltau

ROOT = Path(__file__).parent
OUT = ROOT / "results/analysis/s2_roles"
METHODS = ["sp", "e3t", "fcp", "mep", "hsp", "cole"]
ONION = ["pickup_onion_from_O", "PLACEMENT_IN_POT"]
DISH = ["pickup_dish_from_D", "SOUP_PICKUP", "delivery"]
B = 1000


def si_of(df, who):
    on = sum(df[f"{who}_{e}"] for e in ONION); di = sum(df[f"{who}_{e}"] for e in DISH)
    ok = on + di >= 4
    return ((2 * on / (on + di).where(ok) - 1).abs())


def fit_weights(part_si, human_si, bins):
    # partners with no valid SI episode (almost never touch onions/dishes) cannot be placed on the SI scale:
    # they get weight 0 (an all-zero histogram would otherwise act as free slack in the sum-to-one fit)
    parts = sorted(p for p in part_si if len(part_si[p]) > 0)
    excluded = [p for p in part_si if len(part_si[p]) == 0]
    H = np.stack([np.histogram(part_si[p], bins=bins)[0] / max(len(part_si[p]), 1) for p in parts], 1)
    h = np.histogram(human_si, bins=bins)[0] / len(human_si)
    lam = 10.0
    A = np.vstack([H, lam * np.ones(len(parts))]); b = np.append(h, lam)
    w, _ = nnls(A, b)
    w = w / w.sum()
    out = dict(zip(parts, w)); out.update({p: 0.0 for p in excluded})
    return out, H @ w, h


def boot(cells, w, rng):
    parts = sorted(w); p = np.array([w[k] for k in parts])
    res = np.zeros((B, len(METHODS)))
    for i in range(B):
        pick = rng.choice(len(parts), len(parts), p=p)
        for j, m in enumerate(METHODS):
            res[i, j] = np.mean([(v := cells[m][parts[k]])[rng.integers(0, len(v), len(v))].mean() for k in pick])
    return res


def point(cells, w):
    return np.array([sum(w[p] * cells[m][p].mean() for p in w) for m in METHODS])


def ranks(x):
    return (-x).argsort().argsort() + 1


def main():
    pilot = pd.read_csv(ROOT / "results/pilot_v1.csv")
    human = pd.read_csv(OUT / "player_si.csv"); human = human[human.group == "Human"]
    rows, wrows, flips = [], [], []
    for L in ["random1", "random3", "unident_s"]:
        r = pilot[(pilot.layout == L) & (pilot.pool == "R")].copy()
        r["psi"] = si_of(r, "partner")
        part_si = {p: g.psi.dropna().values for p, g in r.groupby("partner_id")}
        cells = {m: {p: g.reward.values for p, g in r[r.ego_method == m].groupby("partner_id")} for m in METHODS}
        hsi = human[human.layout == L].SI.values
        uni = {p: 1 / len(part_si) for p in part_si}
        results = {}
        for name, bins in [("uniform", None), ("human_5bin", np.linspace(0, 1, 6)),
                           ("human_4bin", np.linspace(0, 1, 5)), ("human_10bin", np.linspace(0, 1, 11))]:
            if bins is None:
                w = uni; fit = h = None
            else:
                w, fit, h = fit_weights(part_si, hsi, bins)
            rng = np.random.default_rng(0)
            bs = boot(cells, w, rng)
            pt = point(cells, w)
            results[name] = (w, bs, pt)
            pool_si = np.concatenate([np.repeat(part_si[p], max(1, int(round(w[p] * 1000)))) for p in w if w[p] > 1e-3 and len(part_si[p])])
            for j, m in enumerate(METHODS):
                rows.append(dict(layout=L, weighting=name, method=m, mean=pt[j],
                                 lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5),
                                 rank=ranks(pt)[j], n_eff=1 / sum(v ** 2 for v in w.values()),
                                 pool_mean_SI=pool_si.mean(), human_mean_SI=hsi.mean()))
            if name != "uniform":
                for p, v in w.items():
                    wrows.append(dict(layout=L, weighting=name, partner=p, weight=v, partner_mean_SI=part_si[p].mean()))
        # significant pairwise flips: uniform vs human_5bin
        _, bu, pu = results["uniform"]; _, bh, ph = results["human_5bin"]
        tau = kendalltau(ranks(pu), ranks(ph)).statistic
        for a, b in itertools.combinations(range(len(METHODS)), 2):
            du, dh = bu[:, a] - bu[:, b], bh[:, a] - bh[:, b]
            cu, ch = np.percentile(du, [2.5, 97.5]), np.percentile(dh, [2.5, 97.5])
            sig = (cu[0] > 0 and ch[1] < 0) or (cu[1] < 0 and ch[0] > 0)
            flips.append(dict(layout=L, a=METHODS[a], b=METHODS[b], diff_uniform=pu[a] - pu[b], diff_human=ph[a] - ph[b],
                              uniform_lo=cu[0], uniform_hi=cu[1], human_lo=ch[0], human_hi=ch[1],
                              rank_flip=np.sign(pu[a] - pu[b]) != np.sign(ph[a] - ph[b]), significant_flip=sig,
                              tau_uniform_vs_human=tau))
    pd.DataFrame(rows).to_csv(OUT / "calibrated_r_scores.csv", index=False)
    pd.DataFrame(wrows).to_csv(OUT / "calibrated_r_weights.csv", index=False)
    fl = pd.DataFrame(flips); fl.to_csv(OUT / "calibrated_r_flips.csv", index=False)
    s = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for L in ["random1", "random3", "unident_s"]:
        print(f"\n=== {L}")
        t = s[s.layout == L].pivot_table(index="method", columns="weighting", values=["mean", "rank"]).round(1)
        print(t.loc[METHODS])
        print(s[s.layout == L].groupby("weighting")[["n_eff", "pool_mean_SI", "human_mean_SI"]].first().round(3))
        f = fl[(fl.layout == L) & fl.rank_flip]
        print("rank flips uniform->human_5bin:", f[["a", "b", "diff_uniform", "diff_human", "significant_flip"]].round(1).to_string(index=False) if len(f) else "none",
              "| tau", round(fl[fl.layout == L].tau_uniform_vs_human.iloc[0], 3))


if __name__ == "__main__":
    main()
