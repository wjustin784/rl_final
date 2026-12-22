"""Post-hoc, report only: would real humans pass the 4.4 check, and is S3 further from humans than humans are from each other?

Random splits of the human pairs into halves of the same size as the real ones (calibration / validation). Per split:
  pass   the ratio of one half lies inside the 95% interval of the other half (exactly the 4.4 rule, with humans as "partner")
  noise  |log ratio of one half - log ratio of the other half|
  S3     |log ratio of the S3 partner - log ratio of the validation-sized half|, the same yardstick
  ideal  the same gap for a partner that sits exactly on the ratio of all humans: the best any script could do
Also the reliability (ICC) of each term: is it a stable trait of a player over maps?

  python -W ignore s3/posthoc/human_vs_human.py [drop66]     drop66: without unident_s game 66 (one 578-step delivery)
"""
import random, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3.h3a import B, LAYOUTS, OUT, add_terms, COUNTS, MIN_SUB, contrast, icc_pair, pair_weights, subtask_table, summary, unit_table
from s3.stats import ci
N, R = 500, 500
COLS = ["log_m_O", "log_LM_O", "log_m", "log_LM"]
CHECK = {"log_m_O": ("slow_onion_s2", "m"), "log_LM_O": ("slow_onion_s2", "LM"), "log_m": ("slow_both_s2", "m"), "log_LM": ("slow_both_s2", "LM")}
sub = subtask_table()
if "drop66" in sys.argv:
    sub = sub[~((sub.layout == "unident_s") & (sub.trial == 66))].reset_index(drop=True)
u = unit_table(sub); pairs = sorted(u.pair.unique()); half = (len(pairs) + 1) // 2
games = u.drop_duplicates(["layout", "trial"])[["layout", "pair"]]
v = pd.read_csv(OUT / "validate_partner.csv"); v = v[v.ego == "normal_partner"].set_index(["partner", "what"])
s3 = np.log([v.ratio[CHECK[c]] for c in COLS])
one = lambda x: np.array([contrast(x, COLS, np.ones((1, len(x))))[c][0, -1] for c in COLS])
rng, nrng = random.Random(11), np.random.default_rng(11)
allh = one(u)
ok, noise, dist, s3ok, ideal = [], [], [], [], []
while len(ok) < N:
    p = pairs[:]; rng.shuffle(p); a, b = set(p[:half]), set(p[half:])
    if max(abs(sum(g.pair in a for g in games[games.layout == l].itertuples()) - sum(g.pair in b for g in games[games.layout == l].itertuples())) for l in LAYOUTS) > 2:
        continue
    ua, ub = (u[u.pair.isin(s)].reset_index(drop=True) for s in (a, b))
    ra, rb = one(ua), one(ub); bs = contrast(ub, COLS, pair_weights(ub, b, R, nrng))
    iv = np.array([ci(bs[c][:, -1][np.isfinite(bs[c][:, -1])]) for c in COLS])
    ok.append((iv[:, 0] <= ra) & (ra <= iv[:, 1])); s3ok.append((iv[:, 0] <= s3) & (s3 <= iv[:, 1]))
    noise.append(np.abs(ra - rb)); dist.append(np.abs(s3 - rb)); ideal.append(np.abs(allh - rb))
ok, noise, dist, s3ok, ideal = map(np.array, (ok, noise, dist, s3ok, ideal))
print(f"{len(pairs)} pairs, halves of {half} and {len(pairs) - half}, {N} random splits")
print(f"{'item':24s}{'S3':>7s}{'humans':>8s} | humans pass  S3 passes | typical human-human gap  S3-human gap  quotient  (ideal script)")
for k, c in enumerate(COLS):
    print(f"{' '.join(CHECK[c]):24s}{np.exp(s3[k]):7.3f}{np.exp(allh[k]):8.3f} | {ok[:, k].mean():11.0%}  {s3ok[:, k].mean():9.0%} | {np.median(noise[:, k]):23.3f}  {np.median(dist[:, k]):12.3f}  {np.median(dist[:, k]) / np.median(noise[:, k]):8.2f}  {np.median(ideal[:, k]) / np.median(noise[:, k]):14.2f}")
print(f"both items of slow_onion: humans {ok[:, :2].all(1).mean():.0%}, S3 {s3ok[:, :2].all(1).mean():.0%}; of slow_both: humans {ok[:, 2:].all(1).mean():.0%}, S3 {s3ok[:, 2:].all(1).mean():.0%}; all four: humans {ok.all(1).mean():.0%}, S3 {s3ok.all(1).mean():.0%}")

key = ["layout", "trial", "pair", "pid"]; n = sub.groupby(key).size()
w = add_terms(sub.groupby(key)[COUNTS].sum())[["m", "LM", "LT", "e"]][n >= MIN_SUB].reset_index()
w = w[w.pair.map(w.groupby("pair").trial.nunique()) >= 2].reset_index(drop=True); ps = sorted(w.pair.unique()); g = np.random.default_rng(12)
print("\n[ICC: is it the same for one player over maps?]")
for col in ("m", "LM", "LT"):
    pt = icc_pair(w.assign(copy_id=0), col)[0]; bs = []
    for _ in range(400):
        x = pd.concat([w[w.pair == ps[k]].assign(copy_id=c) for c, k in enumerate(g.integers(0, len(ps), len(ps)))], ignore_index=True)
        bs.append(icc_pair(x, col)[0])
    s = summary(pt, np.array(bs)); print(f"   {col:3s} {s['est']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]")
