"""Formal runs of S3-A version 2 (S3_METRICS.md 7). Resumable, one CSV row per episode.

  python -W ignore -m s3.v2.run likeness results/s3a_v2_likeness_v1.csv     7.2: pool, R and their references next to seeds 3-4
  python -W ignore -m s3.v2.run h3c      results/s3a_v2_h3c_v1.csv          7.3: scripted control egos
"""
import csv, multiprocessing as mp, os, sys, time, zlib
from s3.games import EGOS, KEY, LAYOUTS, episode_row

METHODS, SEEDS = ("sp", "e3t", "fcp", "mep", "hsp", "cole"), (3, 4)
BASELINE = "near_0947"


def jobs(stage):
    from s3.v2.pool import names
    if stage == "h3c":
        return [dict(stage="v2_h3c", layout=l, ego=e, partner=p, ego_pos=pos, n=200)
                for l in LAYOUTS for e in EGOS for p in [*names("slow"), BASELINE] for pos in (0, 1)]
    from pools import reference_pool
    own = [(p, 4) for p in dict.fromkeys(names())]
    return [dict(stage="v2_likeness", layout=l, ego=f"{m}{s}", partner=p, ego_pos=pos, n=n)
            for l in LAYOUTS for p, n in own + [("raw_1000", 4)] + [(r, 1) for r in reference_pool(l)] for m in METHODS for s in SEEDS for pos in (0, 1)]


def work(j):
    from s3.v2.partners import make
    seed = zlib.crc32("|".join(str(j[k]) for k in KEY).encode()) % 2 ** 31
    try:
        if j["stage"] == "v2_h3c":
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


def main(stage, out):
    todo, done = jobs(stage), set()
    if os.path.exists(out):
        done = {tuple(r[k] for k in KEY) for r in csv.DictReader(open(out))}
    total = len(todo); todo = [j for j in todo if tuple(str(j[k]) for k in KEY) not in done]
    print(f"{total} cells, {sum(j['n'] for j in todo)} games to run in {len(todo)} cells", flush=True)
    t0, w = time.time(), None
    with open(out, "a", newline="") as fh, mp.get_context("fork").Pool(12, maxtasksperchild=8) as pool:
        for i, rows in enumerate(pool.imap_unordered(work, todo)):
            if rows:
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    if fh.tell() == 0:
                        w.writeheader()
                w.writerows(rows); fh.flush()
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                print(f"{i + 1}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
