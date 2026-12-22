"""Post-hoc, report only: how unusual is the gap between the two halves of the human data?
Draw other balanced 9/9 splits with the same rule and compare the weak/strong ratio of the two halves."""
import random, sys
import numpy as np
sys.path.insert(0, ".")
from s3.h3a import subtask_table, unit_table, contrast
from s3.split import load_split
sub = subtask_table(); u = unit_table(sub)
pairs = sorted(u.pair.unique()); cal, val = load_split()
games = u.drop_duplicates(["layout", "trial"])
cols = ["log_m_O", "log_m_D", "log_m", "log_LM"]
def half(ps):
    v = u[u.pair.isin(ps)].reset_index(drop=True)
    c = contrast(v, cols, np.ones((1, len(v))))
    return np.array([c[k][0, -1] for k in cols])
print("pairs", len(pairs))
print("calibration", dict(zip(cols, np.exp(half(cal)).round(3))))
print("validation ", dict(zip(cols, np.exp(half(val)).round(3))))
print("all 18     ", dict(zip(cols, np.exp(half(pairs)).round(3))))
rng = random.Random(1); D = []
while len(D) < 1000:
    p = pairs[:]; rng.shuffle(p); a, b = set(p[:9]), set(p[9:])
    n = [abs(sum((g.layout == l) and (g.pair in a) for g in games.itertuples()) - sum((g.layout == l) and (g.pair in b) for g in games.itertuples())) for l in ("random1", "random3", "unident_s")]
    if max(n) > 1: continue
    D.append(half(a) - half(b))
D = np.array(D); obs = half(cal) - half(val)
for k, c in enumerate(cols):
    x = D[:, k]; x = x[np.isfinite(x)]
    print(f"{c}: observed log gap between halves {obs[k]:+.3f}; |gap| at least this large in {np.mean(np.abs(x) >= abs(obs[k])):.1%} of {len(x)} random splits (sd {x.std():.3f})")
