"""Formal runs of S3-A version 3 (S3_METRICS.md 8). Resumable, one CSV row per game.

  python -W ignore -m s3.v3.run likeness results/s3a_v3_likeness_v1.csv     8.2: the nine partners, R and version 2 next to checkpoint 5 of the seven methods
  python -W ignore -m s3.v3.run h3c      results/s3a_v3_h3c_v1.csv          8.3: scripted control egos

par_copied / par_start: which recording of rhythm.json a game copied and from which step on (-1 for other partners).
"""
import sys, zlib
from s3.games import EGOS, KEY, LAYOUTS, episode_row
from s3.v2 import run as V2

METHODS, SEED = ("sp", "e3t", "fcp", "mep", "hsp", "traj", "cole"), 5      # checkpoint 5 was never used to look at likeness; TrajeDi not at all
SLOW, BASELINE = ("rhy_3", "rhy_2", "rhy_1"), "rhy_9"
N, N_V2, N_R = 6, 2, 2


def jobs(stage):
    from pools import reference_pool
    from s3.v2.pool import names as v2_names
    from s3.v3.partners import NAMES
    if stage == "h3c":
        return [dict(stage="v3_h3c", layout=l, ego=e, partner=p, ego_pos=pos, n=200) for l in LAYOUTS for e in EGOS for p in (*SLOW, BASELINE) for pos in (0, 1)]
    return [dict(stage="v3_likeness", layout=l, ego=f"{m}{SEED}", partner=p, ego_pos=pos, n=n) for l in LAYOUTS
            for p, n in [(p, N) for p in NAMES] + [(p, N_V2) for p in dict.fromkeys(v2_names())] + [(p, N_R) for p in reference_pool(l)]
            for m in METHODS for pos in (0, 1)]


def work(j):
    from s3.v3.partners import make
    seed = zlib.crc32("|".join(str(j[k]) for k in KEY).encode()) % 2 ** 31
    try:
        if j["stage"] == "v3_h3c":
            from s3.rollout import Safe, build, play
            inner = make(j["partner"], seed); pair = [build(j["ego"]), Safe(inner)]
            g = ((log, inner) for log, _ in play(j["layout"], pair if j["ego_pos"] == 0 else pair[::-1], seed, j["n"]))
        else:
            from pools import reference_pool
            from s3.rl_rollout import play_net
            from s3.v2.rank import ego
            spec = reference_pool(j["layout"])[j["partner"]] if j["partner"].startswith("bias") else dict(script=j["partner"])
            g = play_net(j["layout"], ego(j["layout"], j["ego"][:-1], int(j["ego"][-1])), spec, j["ego_pos"], j["n"], seed, slow_seed=seed)
        rows = []
        for e, (log, inner) in enumerate(g):
            beat = getattr(inner, "rhythm", None)
            rows.append({**{k: j[k] for k in KEY}, "episode": e, "par_random": getattr(inner, "fired", -1), "par_copied": beat.copied if beat else -1, "par_start": beat.start if beat else -1, **episode_row(log, j["ego_pos"], inner)})
        return rows
    except Exception as e:  # noqa: BLE001
        print("JOB FAILED", [j[k] for k in KEY], repr(e), flush=True)
        return []


if __name__ == "__main__":
    V2.jobs, V2.work = jobs, work                              # version 2's loop: resumable, 12 processes
    V2.main(*sys.argv[1:3])
