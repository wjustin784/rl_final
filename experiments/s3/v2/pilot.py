"""Pilot for S3-A version 2. Likeness only: no method is compared, ego scores are not looked at.

  python -W ignore -m s3.v2.pilot script results/s3a_v2_pilot_script.csv     next to a script, many speeds, both bases
  python -W ignore -m s3.v2.pilot rl     results/s3a_v2_pilot_rl.csv         the nine partners next to RL companions
  python -W ignore -m s3.v2.pilot rlnear results/s3a_v2_pilot_rl_near.csv    the same, going to the nearest target
  python -W ignore -m s3.v2.pilot rlrefs results/s3a_v2_pilot_rl_refs.csv    R and version 1 next to the same companions

RL companions are the six methods with seeds 1-2, the seeds S2 uses for tuning. Seeds 3-4 are kept for a validation run.
"""
import csv, multiprocessing as mp, os, sys, time, zlib
from s3.games import KEY, LAYOUTS, episode_row

SPEEDS = (0.491, 0.611, 0.730, 0.785, 0.838, 0.887, 0.947, 1.0)   # ninths of the human distribution, capped at 1
GRID = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
METHODS = ("sp", "e3t", "fcp", "mep", "hsp", "cole")


def jobs(stage):
    from s3.v2.partners import name_of
    if stage == "script":
        out = [dict(stage="v2_script", layout=l, ego="normal_partner", partner=name_of(p, b), ego_pos=pos, n=40)
               for l in LAYOUTS for b in ("v2", "raw") for p in GRID for pos in (0, 1)]
        return out + [dict(stage="v2_script", layout=l, ego=e, partner=f, ego_pos=pos, n=100)
                      for l in LAYOUTS for e, f in (("v2_1000", "v2_1000"), ("v2_1000", "v2_0600")) for pos in (0, 1)]
    if stage == "rlrefs":
        from pools import reference_pool
        v1 = [f"slow_{k}_s{i}" for k in ("onion", "both") for i in (1, 2, 3)]
        return [dict(stage="v2_rl", layout=l, ego=f"{m}{s}", partner=p, ego_pos=pos, n=1 if p.startswith("bias") else 2)
                for l in LAYOUTS for p in v1 + list(reference_pool(l)) for m in METHODS for s in (1, 2) for pos in (0, 1)]
    names = [name_of(x) for x in SPEEDS] + ["raw_1000"] if stage == "rl" else [name_of(x, "near") for x in SPEEDS]
    return [dict(stage="v2_rl", layout=l, ego=f"{m}{s}", partner=p, ego_pos=pos, n=2)
            for l in LAYOUTS for p in names for m in METHODS for s in (1, 2) for pos in (0, 1)]


def work(j):
    from s3.v2.partners import make
    seed = zlib.crc32("|".join(str(j[k]) for k in KEY).encode()) % 2 ** 31
    try:
        if j["stage"] == "v2_script":
            from s3.rollout import Safe, build, play
            inner = make(j["partner"], seed); pair = [build(j["ego"]), Safe(inner)]
            g = ((log, inner) for log, _ in play(j["layout"], pair if j["ego_pos"] == 0 else pair[::-1], seed, j["n"]))
        else:
            from pools import ego_spec, reference_pool
            from s3.rl_rollout import play_net
            spec = reference_pool(j["layout"])[j["partner"]] if j["partner"].startswith("bias") else dict(script=j["partner"])
            g = play_net(j["layout"], ego_spec(j["layout"], j["ego"][:-1], int(j["ego"][-1])), spec, j["ego_pos"], j["n"], seed, slow_seed=seed)
        return [{**{k: j[k] for k in KEY}, "episode": e, "par_random": getattr(inner, "fired", -1), **episode_row(log, j["ego_pos"], inner)} for e, (log, inner) in enumerate(g)]
    except Exception as e:  # noqa: BLE001
        print("JOB FAILED", [j[k] for k in KEY], repr(e), flush=True)
        return []


if __name__ == "__main__":
    stage, out = sys.argv[1:3]
    assert not os.path.exists(out), "results are append-only: use a new file name"
    todo, t0, w = jobs(stage), time.time(), None
    print(len(todo), "cells", sum(j["n"] for j in todo), "games", flush=True)
    with open(out, "w", newline="") as fh, mp.get_context("fork").Pool(12, maxtasksperchild=8) as pool:
        for i, rows in enumerate(pool.imap_unordered(work, todo)):
            if rows and w is None:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
            if rows:
                w.writerows(rows); fh.flush()
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                print(f"{i + 1}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
