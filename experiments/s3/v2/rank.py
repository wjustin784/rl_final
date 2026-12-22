"""EXPLORATORY ranking of the seven methods with S3-A version 2 (S3_METRICS.md 7.5). Version 2 did NOT pass validation.

  python -W ignore -m s3.v2.rank results/s3a_v2_rank_explore_v1.csv          resumable, one CSV row per episode
  python -W ignore -m s3.v2.rank /tmp/x.csv --pilot                          a few cells, for the running time only

Pools: the nine S3 partners (8 games each; the two with p = 1 are one partner with 16 games) and R (20 partners, 2 games each).
The seed of a cell does not depend on the method, so every method meets the same partner randomness.
"""
import csv, multiprocessing as mp, os, sys, time, zlib
from collections import Counter

METHODS, SEEDS = ("sp", "e3t", "fcp", "mep", "hsp", "traj", "cole"), (1, 2, 3, 4, 5)
KEY = ["layout", "method", "ego_seed", "pool", "partner", "ego_pos"]
N_S3, N_R = 8, 2


def ego(layout, method, seed):
    from pools import ego_spec
    if method == "traj":                # not in pools.py; the same population size (36) as FCP, MEP and HSP
        return dict(config=f"{layout}/policy_config/rnn_policy_config.pkl", actor=f"{layout}/traj/s2/traj-S2-s36/{seed}.pt")
    return ego_spec(layout, method, seed)


def jobs():
    from pools import reference_pool
    from s3.games import LAYOUTS
    from s3.v2.pool import names
    return [dict(layout=l, method=m, ego_seed=s, pool=pool, partner=p, ego_pos=pos, n=n) for l in LAYOUTS
            for pool, p, n in [("S3", p, N_S3 * k) for p, k in Counter(names()).items()] + [("R", p, N_R) for p in reference_pool(l)]
            for s in SEEDS for pos in (0, 1) for m in METHODS]


def work(j):
    from pools import reference_pool
    from s3.games import episode_row
    from s3.rl_rollout import play_net
    import s3.v2.partners  # noqa: F401  registers the partners by name
    seed = zlib.crc32("|".join(["s3a-v2-rank-explore-v1", *(str(j[k]) for k in KEY if k != "method")]).encode()) % 2 ** 31
    try:
        spec = reference_pool(j["layout"])[j["partner"]] if j["pool"] == "R" else dict(script=j["partner"])
        g = play_net(j["layout"], ego(j["layout"], j["method"], j["ego_seed"]), spec, j["ego_pos"], j["n"], seed, slow_seed=seed)
        return [{**{k: j[k] for k in KEY}, "episode": e, **episode_row(log, j["ego_pos"], inner)} for e, (log, inner) in enumerate(g)]
    except Exception as e:  # noqa: BLE001
        print("JOB FAILED", [j[k] for k in KEY], repr(e), flush=True)
        return []


def main(out, pilot=False):
    todo, done = jobs(), set()
    if pilot:                           # every method, map and pool once; prints no scores
        todo = [j for j in todo if j["ego_seed"] == 1 and j["ego_pos"] == 0 and j["partner"] in ("near_0611", "near_0887", "bias10_final", "bias2_final", "bias3_final")]
    if os.path.exists(out):
        done = {tuple(r[k] for k in KEY) for r in csv.DictReader(open(out))}
    total = len(todo); todo = [j for j in todo if tuple(str(j[k]) for k in KEY) not in done]; games = sum(j["n"] for j in todo)
    print(f"{total} cells, {games} games to run in {len(todo)} cells", flush=True)
    t0, w, played, failed = time.time(), None, 0, 0
    with open(out, "a", newline="") as fh, mp.get_context("fork").Pool(12, maxtasksperchild=8) as pool:
        for i, rows in enumerate(pool.imap_unordered(work, todo)):
            played += len(rows); failed += not rows
            if rows:
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    if fh.tell() == 0:
                        w.writeheader()
                w.writerows(rows); fh.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                m = (time.time() - t0) / 60; print(f"{i + 1}/{len(todo)} cells  {played} games  {m:.1f} min  about {m * (games - played) / max(played, 1):.0f} min left  failed cells {failed}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--pilot" in sys.argv)
