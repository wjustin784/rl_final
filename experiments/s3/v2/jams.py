"""Pilot: how often do the H3c control egos jam with version 2 partners? Only progress is recorded, no scores.

A game is jammed when nothing useful happens for 50 steps in a row (S3_METRICS.md 2.4, P2: at most 10% of the games).
"""
import multiprocessing as mp, sys, zlib
import numpy as np, pandas as pd
from s3.games import EGOS, LAYOUTS
from s3.rollout import Safe, build, play
from s3.v2.partners import make
P = ("raw_1000", "near_1000", "near_0947", "near_0887", "near_0838", "near_0730", "near_0491")


def cell(j):
    lay, ego, p, pos, n = j
    pair = [build(ego), Safe(make(p, 7))]; out = []
    for log, _ in play(lay, pair if pos == 0 else pair[::-1], zlib.crc32(repr(j).encode()) % 2 ** 31, n):
        t = np.nonzero((log.ev != 0).any(1))[0]
        out.append(np.diff(np.concatenate([[-1], t, [log.T]])).max() - 1 >= 50)
    return lay, ego, p, np.mean(out)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    with mp.get_context("fork").Pool(12) as pool:
        r = pool.map(cell, [(l, e, p, pos, n) for l in LAYOUTS for e in EGOS for p in P for pos in (0, 1)], chunksize=1)
    print(f"share of jammed games (%), {2 * n} games per cell")
    print((pd.DataFrame(r, columns=["layout", "ego", "partner", "jam"]).groupby(["layout", "ego", "partner"]).jam.mean().unstack()[list(P)] * 100).round(0).astype(int).to_string())
