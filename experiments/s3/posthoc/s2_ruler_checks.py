"""Post-hoc, report only: does s2_ruler.py depend on its choices? Other unit (one value per player x game), values from the
subtasks that were not used for grouping, and the share of humans below R with R at the same level of noise."""
import sys, io, contextlib; sys.path.insert(0, "."); sys.path.insert(0, "s3/posthoc")
with contextlib.redirect_stdout(io.StringIO()):
    import s2_ruler as Z
import numpy as np, pandas as pd
from human_likeness import dist_to_human, noise_ceiling
from s3.h3a import LAYOUTS
from s3.validate import agent_units
rng = np.random.default_rng(1)
u = Z.u.copy()
# (a) weak third, values from the even subtasks only (groups were formed on the odd ones), one value per player x game;
#     agents: one value per three games, the same length of play
evref = {l: np.exp(u[u.layout == l].sort_values("group_LT").tail(int((u.layout == l).sum()) // 3).log_m.mean()) for l in LAYOUTS}
u["speed"], u["path"], u["unit"] = np.exp(u.log_m) / u.layout.map(evref), np.exp(u.log_LM), u.trial
def units(csv, ego=None):
    d = agent_units(pd.read_csv(csv)); d = d if ego is None else d[d.ego == ego]
    n = np.exp(d[d.partner == "normal_partner"].groupby("layout").log_m.mean())
    return d.assign(speed=np.exp(d.log_m) / d.layout.map(n), path=np.exp(d.log_LM)).reset_index(drop=True).assign(unit=lambda x: x.index)
R, S = units("results/s3a_h3b_v1.csv"), units("results/s3a_h3c_v1.csv", "normal_partner")
R = R[R.partner != "normal_partner"]; SL = S[S.partner.isin(Z.B_SLOW)]; N = S[S.partner == "normal_partner"]
for title, pick in (("weak third, even subtasks only, per game", "head"), ("all humans, even subtasks only, per game", None)):
    hh = pd.concat([getattr(u[u.layout == l].sort_values("group_LT"), pick)(int((u.layout == l).sum()) // 3) if pick else u[u.layout == l] for l in LAYOUTS])
    print("\n==", title)
    for m in ("speed", "path"):
        c = noise_ceiling(hh, m, rng)
        for name, p in (("R", R), ("S3 slow", SL), ("normal", N)):
            r = [dist_to_human(hh[hh.layout == l], p[p.layout == l], m, c[l][2], rng) / c[l][1] for l in LAYOUTS]
            print(f"  {m:5s} {name:8s}", [round(x, 2) for x in r], f"passes {sum(x <= 1 for x in r)}/3")
# (b) share of humans below R, with R at the same level of noise (units, not partner averages)
print("\n== share of human player-games slower than R, per map")
for l in LAYOUTS:
    h, r = u[u.layout == l].speed.dropna(), R[(R.layout == l)].dropna(subset=["speed"])
    w = r.groupby("partner").speed.transform("size"); q = np.sort(r.speed.values); pm = r.groupby("partner").speed.mean()
    cum = r.assign(w=1 / w).sort_values("speed"); p5 = cum.speed.values[np.searchsorted(np.cumsum(cum.w) / cum.w.sum(), .05)]
    weakmax = u[u.layout == l].sort_values("group_LT").head(len(u[u.layout == l]) // 3).speed
    print(f"  {l}: humans below R's 5th percentile ({p5:.2f}): {(h < p5).mean():.0%}; below the slowest partner's mean ({pm.min():.2f}): {(h < pm.min()).mean():.0%}; R partners whose mean is at or below the weak third's mean ({weakmax.mean():.2f}): {[f'{k} {v:.2f}' for k, v in pm.items() if v <= weakmax.mean()]}")
