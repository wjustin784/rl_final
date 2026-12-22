"""The nine speeds of S3-A version 2 (S3_METRICS.md 7.1).  `python -W ignore -m s3.v2.pool` writes pool.json once."""
import json
from pathlib import Path
import numpy as np
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table

FILE = Path(__file__).parent / "pool.json"
PARTS = {"slow": (0, 3), "middle": (3, 6), "fast": (6, 9)}


def load():
    return json.loads(FILE.read_text())


def names(part=None):
    """Partner names, slow to fast. The two partners with p = 1 are one and the same, so it appears twice."""
    from s3.v2.partners import name_of
    a, b = PARTS[part] if part else (0, 9)
    return [name_of(p, "near") for p in load()["p"][a:b]]


def compute():
    sub = subtask_table(); key = ["layout", "trial", "pair", "pid"]
    g = sub.groupby(key); m = add_terms(g[COUNTS].sum()).m[g.size() >= MIN_SUB].rename("all").reset_index()
    u = unit_table(sub).merge(m, on=key); per = {}
    for l in LAYOUTS:
        x = u[u.layout == l].sort_values("group_LT", kind="stable")
        ref = np.exp(np.log(x["all"].tail(len(x) // 3)).mean())
        per[l] = np.quantile(x["all"] / ref, (np.arange(9) + .5) / 9)
    q = np.mean(list(per.values()), 0)
    return dict(rule="ninths of the human speed distribution (all 19 pairs), averaged over maps, capped at 1",
                p=[round(float(min(v, 1)), 3) for v in q], uncapped=[round(float(v), 3) for v in q], per_map={l: v.round(3).tolist() for l, v in per.items()})


if __name__ == "__main__":
    pool = compute(); print(json.dumps(pool, indent=1))
    if FILE.exists():
        print("pool.json already exists;", "identical" if load() == pool else "DIFFERENT, not overwritten")
    else:
        FILE.write_text(json.dumps(pool, indent=1) + "\n"); print("wrote", FILE)
