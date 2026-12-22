"""Same egos, four kinds of partner: how much of the score gap to the human proxy goes away when S3-A moves at the raw speed of people? (post-hoc, report only)

  python -W ignore -m s3.v2.raw_speed_report results/s3a_rawspeed_check_v1.csv

Only the egos of the raw-speed run: six methods, checkpoints 3 and 4, both seats. S3-A, R and S5 are the games of s3/v2/return_dist.py cut down to those egos.
The egos are company for the partner; the methods are not compared or ranked here.
"""
import sys
import numpy as np, pandas as pd
from s3.games import LAYOUTS
from s3.h3a import COUNTS, MIN_SUB, add_terms, subtask_table
from s3.v2 import run
from s3.v2.return_dist import above, load, overlap

KEY = ["layout", "method", "ego_seed", "ego_pos"]


def terms(d, by):
    g = d.groupby(by).sum(numeric_only=True); return add_terms(pd.DataFrame({k: g[f"par_std_{k}_O"] + g[f"par_std_{k}_D"] for k in COUNTS}))


if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1]); n = d.groupby(["layout", "ego", "partner", "ego_pos"]).size(); assert len(n) == 3 * 12 * 9 * 2 and (n == 4).all(), "the run is not complete"
    acts = d.groupby("partner").par_acted.mean() / 400; assert (d.ego_acted == 400).all() and not d.par_failed.any() and all(abs(x - int(p[-4:]) / 1000) < .01 for p, x in acts.items()), "the partners do not act as often as set"
    print(f"{len(d)} games, no script errors; share of steps on which a partner acts, set and measured: " + ", ".join(f"{int(p[-4:]) / 1000:.2f}/{x:.2f}" for p, x in acts.items()))
    sub = subtask_table(); key = ["layout", "trial", "pair", "pid"]; k = sub.groupby(key).size(); v = add_terms(sub.groupby(key)[COUNTS].sum())[k >= MIN_SUB].reset_index()
    t = terms(d, ["layout", "partner"]).m.unstack("layout")[list(LAYOUTS)]; print("\nraw speed of the nine partners (share of the steps without waiting that do something), and of people"); print(t.round(2).to_string())
    print("people, 10th / 50th / 90th percentile: " + "; ".join(f"{l} " + " / ".join(f"{x:.2f}" for x in v[v.layout == l].m.quantile([.1, .5, .9])) for l in LAYOUTS))
    print("partners, average: " + ", ".join(f"{l} {t[l].mean():.2f}" for l in LAYOUTS) + "; people, average: " + ", ".join(f"{l} {v[v.layout == l].m.mean():.2f}" for l in LAYOUTS))

    d["method"], d["ego_seed"] = d.ego.str[:-1], d.ego.str[-1].astype(int); egos = set(zip(d.method, d.ego_seed)); a = load(); a = a[[x in egos for x in zip(a.method, a.ego_seed)]]
    t = pd.concat([a, d.assign(pool="S3-A raw")[KEY + ["pool", "reward"]]], ignore_index=True); order = ["R", "S3-A", "S3-A slowest", "S3-A raw", "S5", "S5 new"]
    print("\ngames per pool"); print(t.groupby(["pool", "layout"]).size().unstack().loc[order].to_string())
    print("\nscore: mean over methods of the method's mean; 10th-90th percentile of single games")
    m = t.groupby(["pool", "layout", "method"]).reward.mean().groupby(["pool", "layout"]).mean().unstack()[list(LAYOUTS)].loc[order]; q = t.groupby(["pool", "layout"]).reward.quantile([.1, .9]).unstack()
    print(pd.DataFrame({l: [f"{m.loc[p, l]:.0f} ({q.loc[(p, l), .1]:.0f}-{q.loc[(p, l), .9]:.0f})" for p in order] for l in LAYOUTS}, index=order).to_string())
    rng = np.random.default_rng(0)
    for s5 in ("S5", "S5 new"):
        print(f"\nsame ego, against {s5}: ratio of the scores (mean over methods) | overlap of the two distributions | a random game scores higher in")
        for p in order[:4]:
            row = []
            for l in LAYOUTS:
                g = {x: y.reward.to_numpy() for x, y in t[t.layout == l].groupby(["pool", "method"])}; r = np.array([(g[p, w].mean() / g[s5, w].mean(), overlap(g[p, w], g[s5, w]), above(g[p, w], g[s5, w])) for w in run.METHODS])
                row.append(f"{l} {r[:, 0].mean():.2f} (methods {r[:, 0].min():.2f}-{r[:, 0].max():.2f}) | {r[:, 1].mean():.0%} | {r[:, 2].mean():.0%}")
            print(f"  {p:13}" + "   ".join(row))
    print()
    for s5 in ("S5", "S5 new"): print(f"part of the gap between S3-A and {s5} that is gone at raw human speed: " + ", ".join(f"{l} {(m.loc['S3-A', l] - m.loc['S3-A raw', l]) / (m.loc['S3-A', l] - m.loc[s5, l]):.0%}" for l in LAYOUTS))
    print("score at each raw speed (mean over methods)"); print(d.groupby(["partner", "layout", "method"]).reward.mean().groupby(["partner", "layout"]).mean().unstack()[list(LAYOUTS)].round(0).to_string())
