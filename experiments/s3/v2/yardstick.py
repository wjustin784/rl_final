"""How far apart are weak and strong? Random halves of the people as the yardstick for R and for S3-A (post-hoc, report only, writes nothing).

  python -W ignore -m s3.v2.yardstick

One number per metric: weak third / strong third by overall efficiency, inside a map, then averaged over the maps (all as means of logs). Groups come
from one half of the subtasks or games and the values from the other half for people and R; S3-A's thirds are its slow, middle and fast partners
(s3/v2/fig_source.py). Yardstick: the same number for a random half of the 19 pairs, 4,000 splits, so 8,000 halves: what another small group of people
could have given. S3-A's speeds were set from all 19 pairs, so its place on SPEED is a setting and no evidence; on PATH nothing was set to a number.
"""
import zlib
import numpy as np, pandas as pd
from s3.h3a import LAYOUTS, contrast, subtask_table, unit_table
from s3.v2.fig_source import s3a_table, table

RNG, N, COLS, NAME = np.random.default_rng(zlib.crc32(b"S3-v2-yardstick")), 4000, ["log_m", "log_LM"], {"log_m": "speed", "log_LM": "path"}
WHERE = (*LAYOUTS, "average")


def ratio(t, who):
    """{metric: [three maps, average]} of log weak - log strong, from the table behind the figures."""
    g = t[t.who == who].groupby(["layout", "group"])[COLS].mean(); out = {}
    for c in COLS: x = [g.loc[(l, 0), c] - g.loc[(l, 2), c] for l in LAYOUTS]; out[c] = np.array(x + [np.mean(x)])
    return out


def resampled(t, who, unit, n=4000):
    """Interval: the dots of each third are drawn again (R: partners; S3-A: games, its partners are designed)."""
    d = {(l, g): x[COLS].to_numpy() for (l, g), x in t[t.who == who].groupby(["layout", "group"])}; out = np.zeros((n, 4, 2))
    for i, l in enumerate(LAYOUTS):
        m = [d[l, g][RNG.integers(0, len(d[l, g]), (n, len(d[l, g])))].mean(1) for g in (0, 2)]; out[:, i] = m[0] - m[1]
    out[:, 3] = out[:, :3].mean(1); return {c: out[..., k] for k, c in enumerate(COLS)}


if __name__ == "__main__":
    u = unit_table(subtask_table()); pairs = sorted(u.pair.unique()); one = contrast(u, COLS, np.ones((1, len(u)))); half = {c: [] for c in COLS}
    for _ in range(N):
        a = {pairs[i] for i in RNG.permutation(len(pairs))[:len(pairs) // 2]}
        for on in (u.pair.isin(a), ~u.pair.isin(a)):
            x = u[on].reset_index(drop=True); t = contrast(x, COLS, np.ones((1, len(x))))
            for c in COLS: half[c].append(t[c][0])
    half = {c: np.array(v) for c, v in half.items()}; h, s = table(), s3a_table(); R, S = ratio(h, "R"), ratio(s, "S3-A"); bR, bS = resampled(h, "R", "partner"), resampled(s, "S3-A", "game")
    for c in COLS: assert np.allclose(ratio(h, "human")[c], one[c][0], atol=1e-9), "the figure and the contrast must agree on people"
    print("dots per map and third (weak, middle, strong): " + "; ".join(f"{w} " + " / ".join(str(tuple(int(((t.who == w) & (t.layout == l) & (t.group == g)).sum()) for g in (0, 1, 2))) for l in LAYOUTS) for w, t in (("human", h), ("R", h), ("S3-A", s))))
    print(f"{len(half['log_m'])} halves; counts below are numbers of halves")
    q = lambda x: f"{np.exp(np.nanquantile(x, .025)):.2f}-{np.exp(np.nanquantile(x, .975)):.2f}"
    for c in COLS:
        print(f"\n{NAME[c]}: weak / strong"); rows = {}
        for i, l in enumerate(WHERE):
            v = half[c][:, i]; rows[l] = {"all people": f"{np.exp(one[c][0, i]):.2f}", "random half of people, 95%": q(v), "R [95%]": f"{np.exp(R[c][i]):.2f} [{q(bR[c][:, i])}]", "S3-A [95%]": f"{np.exp(S[c][i]):.2f} [{q(bS[c][:, i])}]",
                                          "halves as far out as R": int((v >= R[c][i]).sum() if c == "log_m" else (v <= R[c][i]).sum()), "halves at least as high as S3-A": int((v >= S[c][i]).sum())}
        print(pd.DataFrame(rows).T.to_string())
