"""Post-hoc, report only: how far apart are the slow and the fast members of each pool? No reference is needed.

Same steps for humans (player x game) and for R (partner), per map: rank, take the lowest and the highest third, and
divide the speed m of the low third by that of the high third. Any common factor (recording rate, reference) cancels.
Two rankings: by overall efficiency L/T, as in S3_METRICS.md, and by speed itself.
Ranking uses one half of the data and the ratio the other half, for both (humans: odd / even subtasks; R: odd / even
groups of three games), so a partner or a player is not called slow because of the games the ratio is measured on.
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table
from s3.validate import agent_units
rng = np.random.default_rng(0); B = 2000
TERMS = ["log_m", "log_LM"]

sub = subtask_table(); key = ["layout", "trial", "pair", "pid"]; n = sub.groupby(key).size(); keep = n[n >= MIN_SUB].index
half = {p: add_terms(sub[sub.num % 2 == p].groupby(key)[COUNTS].sum()).reindex(keep) for p in (0, 1)}
H = half[0][TERMS].copy(); H["by_LT"], H["by_m"] = np.log(half[1].LT), np.log(half[1].m); H = H.reset_index().dropna()
d = agent_units(pd.read_csv("results/s3a_h3b_v1.csv")); d = d[d.partner != "normal_partner"]
d["log_LT"] = d.log_LM + d.log_e + d.log_m
p = {k: d[d.unit % 2 == k].groupby(["layout", "partner"])[TERMS + ["log_LT"]].mean() for k in (0, 1)}
R = p[0][TERMS].copy(); R["by_LT"], R["by_m"] = p[1].log_LT, p[1].log_m; R = R.reset_index().dropna()


def spread(x, by, col):
    """exp(low third - high third) per map and the average over maps in logs."""
    out = []
    for lay in LAYOUTS:
        s = x[x.layout == lay].sort_values(by, kind="stable"); k = len(s) // 3
        out.append(s[col].head(k).mean() - s[col].tail(k).mean())
    return np.array(out + [np.mean(out)])


def boot_humans(by, col):
    pairs = H.pair.unique(); g = {q: H[H.pair == q] for q in pairs}
    return np.exp(np.percentile([spread(pd.concat([g[q] for q in rng.choice(pairs, len(pairs))]), by, col)[-1] for _ in range(B // 4)], [2.5, 97.5]))


print("members per map: humans " + " ".join(str((H.layout == l).sum()) for l in LAYOUTS) + " | R " + " ".join(str((R.layout == l).sum()) for l in LAYOUTS))
no7 = R[~((R.layout == "unident_s") & (R.partner == "bias7_final"))]
for by, title in (("by_LT", "ranked by overall efficiency"), ("by_m", "ranked by speed")):
    for col, what in (("log_m", "speed"), ("log_LM", "path")):
        print(f"\n{title}: {what} of the low third / the high third        " + "  ".join(LAYOUTS) + "  average")
        lo, hi = boot_humans(by, col)
        for name, x in (("humans", H), ("R", R), ("R without bias7_final", no7)):
            print(f"   {name:24s}" + "  ".join(f"{v:7.2f}" for v in np.exp(spread(x, by, col))) + (f"   [{lo:.2f}, {hi:.2f}]" if name == "humans" else ""))
