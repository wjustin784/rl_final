"""Post-hoc, report only: why did version 3 fail judgement B on random1? Nothing here changes the verdict (S3_METRICS.md 8.4).

  python -W ignore -m s3.v3.why_b

Failed item: the advantage in workload is there at all three levels, but its growth with slowness (slope of I_M3') is not clearly above 0.
1. Does it depend on the random numbers of the bootstrap?  2. The pilot's run of the same size next to the formal one, and both together.
3. If both runs together are the truth, how often does one run of this size pass?
"""
import numpy as np, pandas as pd
from s3 import h3c as V1
from s3.v3 import h3c as J

ITEMS = {"2": "score advantage", "2 (A2)": "workload advantage", "4": "growth of the score advantage", "4 (A2)": "growth of the workload advantage"}
KEY = ["layout", "ego", "partner", "ego_pos"]

if __name__ == "__main__":
    new = pd.read_csv("results/s3a_v3_h3c_v1.csv"); old = pd.read_csv("results/s3a_closer_h3c_v1.csv"); old = old[old.partner.isin(J.AS_V1)]
    runs = {"formal": new, "pilot": old, "both": pd.concat([new, old], ignore_index=True)}
    print("1. growth of the workload advantage on random1, 20 other bootstrap seeds: lower end of the interval " + " ".join(f"{t[t.item == '4 (A2)'].lo.iloc[0]:+.3f}" for t in (J.judge(new[new.layout == "random1"].pipe(lambda x: pd.concat([x.assign(layout=l) for l in V1.LAYOUTS])), np.random.default_rng(s))["random1"][0] for s in range(20))))
    print("\n2. both runs (estimate [95% interval])")
    for l in V1.LAYOUTS:
        print(l)
        for name, d in runs.items():
            t, v = J.judge(d, np.random.default_rng(J.SEED))[l]; print(f"   {name:7s}" + " | ".join(f"{w}: " + " / ".join(f"{r.est:.3f} [{r.lo:.3f}, {r.hi:.3f}]" for r in t[t.item == i].itertuples()) for i, w in ITEMS.items() if i != "2"))
    rng, n = np.random.default_rng(0), 100; cells = {k: g.reset_index(drop=True) for k, g in runs["both"].groupby(KEY)}; ok = {l: [] for l in V1.LAYOUTS}; why = {l: [] for l in V1.LAYOUTS}
    for b in range(n):
        x = pd.concat([g.iloc[rng.integers(0, len(g), 200)] for g in cells.values()], ignore_index=True)
        for l, (t, v) in J.judge(x, np.random.default_rng(b)).items(): ok[l].append(v["pass"]); why[l] += [k for k, q in v.items() if not q and k not in ("checks", "pass", "preconditions")]
    print(f"\n3. share of {n} runs drawn from both together that pass: " + ", ".join(f"{l} {np.mean(ok[l]):.0%}" for l in V1.LAYOUTS)); print("   items that fail:", {l: dict(pd.Series(why[l], dtype=object).value_counts()) for l in V1.LAYOUTS})
