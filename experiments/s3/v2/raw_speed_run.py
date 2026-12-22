"""What would the same egos score if S3-A had the RAW speeds of people? A check, not a new version of S3-A: the pool and its speeds stay as they are.

  python -W ignore -m s3.v2.raw_speed_run results/s3a_rawspeed_check_v1.csv            resumable, one CSV row per game
  python -W ignore -m s3.v2.raw_speed_run /tmp/x.csv --pilot                           a few cells first

The script of S3-A with the nine p that copy the raw speeds of people (s3/v2/raw_speed.py, part 2). Everything else is as in the likeness run of
version 2 (s3/v2/run.py): the same six methods with checkpoints 3 and 4, both seats, four games. The egos are only company for the partner; the methods
are not compared here, so this is not a ranking run.
"""
import sys
from s3.games import LAYOUTS
from s3.v2 import run

P = (0.24, 0.29, 0.35, 0.38, 0.40, 0.43, 0.46, 0.50, 0.54)


def jobs(stage):
    from s3.v2.partners import name_of
    todo = [dict(stage=stage, layout=l, ego=f"{m}{s}", partner=name_of(p, "near"), ego_pos=pos, n=4) for l in LAYOUTS for p in P for m in run.METHODS for s in run.SEEDS for pos in (0, 1)]
    return [dict(j, n=1) for j in todo if j["partner"] in ("near_0240", "near_0540") and j["ego"] in ("e3t3", "fcp4") and j["ego_pos"] == 0] if "--pilot" in sys.argv else todo


if __name__ == "__main__":
    run.jobs = jobs; run.main("rawspeed_check", sys.argv[1])
