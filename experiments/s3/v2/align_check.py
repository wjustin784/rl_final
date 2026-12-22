"""Is "S3-A is closer to humans than R on speed" a product of how speeds are aligned? (post-hoc, report only, writes nothing)

  python -W ignore -m s3.v2.align_check

Raw speed m = effective / (effective + idle) cannot be compared between people and scripts: the recording leaves gaps between key presses.
Verdict A divides people by their strong third and both pools by a partner that acts on every step (S3-A: p = 1; R: normal_partner).
Here the same 400-step units are compared under other alignments. A ratio is the distance to humans / the human noise ceiling (<= 1 passes).
"""
import numpy as np, pandas as pd
from human_likeness import dist_to_human, noise_ceiling
from s3.h3a import LAYOUTS, subtask_table, unit_table
from s3.v2.pool import names
from s3.v2.validate import PLAIN, agent_table, human_table, pick, thirds_of

d = pd.read_csv("results/s3a_v2_likeness_v1.csv"); nine = names(); own = list(dict.fromkeys(nine))
seg, _ = human_table(); seg = seg.reset_index(drop=True)
v2 = pick(agent_table(d[d.partner.isin(own)], own[-1]), nine).reset_index(drop=True)
r = agent_table(d[d.partner.str.startswith("bias") | (d.partner == PLAIN)], PLAIN); full = {"S3-A": v2[v2.partner == own[-1]], "R": r[r.partner == PLAIN]}; r = r[r.partner != PLAIN].reset_index(drop=True)
gm = lambda x: float(np.exp(np.log(x.dropna()).mean())); parts = thirds_of(unit_table(subtask_table()))


def top_third(t):
    """Raw speed of the most efficient third of the partners of a pool, per map (the alignment of the figures)."""
    out = {}
    for l in LAYOUTS:
        x = t[t.layout == l].dropna(subset=["m"]); e = np.log(x.LT).groupby(x.partner).mean()
        if x.partner.nunique() == 8 and own[-1] in e.index: e = pd.concat([e, e[[own[-1]]].rename({own[-1]: own[-1] + "b"})])          # p = 1 is two of the nine
        o = [n.rstrip("b") if n.startswith("near") else n for n in e.sort_values().index[-(len(e) // 3):]]
        out[l] = float(np.exp(np.mean([np.log(x[x.partner == n].m).mean() for n in o])))
    return out


def human_ref(how):
    u = unit_table(subtask_table()); out = {}
    for l in LAYOUTS:
        x = u[u.layout == l].sort_values("group_LT", kind="stable"); n = len(x)
        s = {"tenth": x.sort_values("log_m").tail(max(1, n // 10)), "third": x.tail(n // 3), "half": x.tail(n // 2), "middle": x.iloc[n // 3:n - n // 3], "all": x}[how]
        out[l] = float(np.exp(s.log_m.mean()))
    return out


one = {l: 1.0 for l in LAYOUTS}; script = {k: {l: float(t[t.layout == l].m.mean()) for l in LAYOUTS} for k, t in full.items()}
mean = lambda t: {l: gm(t[t.layout == l].m) for l in LAYOUTS}
CASES = [("raw speed, nothing divided (not a fair comparison)", one, one, one),
         ("full-speed script = fastest tenth of humans", human_ref("tenth"), script["S3-A"], script["R"]),
         ("full-speed script = strong third of humans (verdict A)", human_ref("third"), script["S3-A"], script["R"]),
         ("full-speed script = strong half of humans", human_ref("half"), script["S3-A"], script["R"]),
         ("full-speed script = middle third of humans", human_ref("middle"), script["S3-A"], script["R"]),
         ("full-speed script = average human", human_ref("all"), script["S3-A"], script["R"]),
         ("each group / its own strong third (the figures)", human_ref("third"), top_third(v2), top_third(r)),
         ("each group / its own average (spread only)", mean(seg), mean(v2), mean(r))]
print("raw speed of the full-speed script: " + " | ".join(f"{k} " + " ".join(f"{v:.2f}" for v in x.values()) for k, x in script.items()))
print(f"\n{'alignment':58s}{'S3-A':>22s}{'R':>24s}   S3-A closer on")
for name, hr, sr, rr in CASES:
    h, a, b = (t.assign(speed=t.m / t.layout.map(x)) for t, x in ((seg, hr), (v2, sr), (r, rr))); rng = np.random.default_rng(0); c = noise_ceiling(h, "speed", rng)
    q = {k: [dist_to_human(h[h.layout == l], t[t.layout == l], "speed", c[l][2], rng) / c[l][1] for l in LAYOUTS] for k, t in (("S3-A", a), ("R", b))}
    print(f"{name:58s}" + "".join("   " + " ".join(f"{x:5.2f}" for x in q[k]) + f" {sum(x <= 1 for x in q[k])}/3" for k in q) + f"   {sum(x < y for x, y in zip(q['S3-A'], q['R']))}/3 maps")
print("\nspread inside a group, no alignment needed: standard deviation of log speed per map")
for k, t in (("humans", seg), ("S3-A", v2), ("R", r)): print(f"   {k:7s}" + "  ".join(f"{l} {np.log(t[t.layout == l].m.dropna()).std():.2f}" for l in LAYOUTS))
