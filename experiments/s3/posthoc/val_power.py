"""Post-hoc, report only: how often would the 4.4 test on m fail even if the two halves came from the same people?
For random balanced 9/9 splits: is the point estimate of one half inside the 95% interval of the other half?"""
import random, sys
import numpy as np
sys.path.insert(0, ".")
from s3.h3a import subtask_table, unit_table, contrast, pair_weights
u = unit_table(subtask_table()); pairs = sorted(u.pair.unique())
games = u.drop_duplicates(["layout", "trial"]); cols = ["log_m_O", "log_m_D", "log_m"]
rng, nrng, hit, n = random.Random(2), np.random.default_rng(2), np.zeros(3), 0
low = np.zeros(3); wid = []
while n < 300:
    p = pairs[:]; rng.shuffle(p); a, b = set(p[:9]), set(p[9:])
    k = [abs(sum((g.layout == l) and (g.pair in a) for g in games.itertuples()) - sum((g.layout == l) and (g.pair in b) for g in games.itertuples())) for l in ("random1", "random3", "unident_s")]
    if max(k) > 1: continue
    va, vb = (u[u.pair.isin(s)].reset_index(drop=True) for s in (a, b))
    one = contrast(va, cols, np.ones((1, len(va)))); bs = contrast(vb, cols, pair_weights(vb, b, 1000, nrng))
    w = []
    for i, c in enumerate(cols):
        x = bs[c][:, -1]; lo, hi = np.percentile(x[np.isfinite(x)], [2.5, 97.5]); e = one[c][0, -1]
        hit[i] += lo <= e <= hi; low[i] += e < lo; w.append(hi - lo)
    wid.append(w); n += 1
for i, c in enumerate(cols):
    print(f"{c}: calibrated value inside the other half's interval in {hit[i] / n:.0%} of {n} random splits; below it in {low[i] / n:.0%}; mean log width {np.mean([w[i] for w in wid]):.2f}")
print("all three inside is not computed; slow_onion and slow_both are the pool types")
