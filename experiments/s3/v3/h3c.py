"""Judgement B of S3-A version 3: does the pool reward covering for a slow partner, and only that? (S3_METRICS.md 8.3)

  python -W ignore -m s3.v3.h3c results/s3a_v3_h3c_v1.csv

Statistics, thresholds and control egos of 7.3 (s3/v2/h3c.py, used as it is). Slow levels: rhy_3, rhy_2, rhy_1. Baseline: rhy_9, the fastest ninth of people.
"""
import json, sys, zlib
import numpy as np, pandas as pd
from s3 import h3c as V1
from s3.v2 import h3c as V2
from s3.v3.partners import share
from s3.v3.run import BASELINE, SLOW
from s3.v3.validate import OUT

SEED = zlib.crc32(b"S3-v3-h3c-boot-v1")
AS_V1 = {BASELINE: V1.NORMAL, **{n: "slow_both" + l for l, n in zip(V1.LEVELS, SLOW)}}        # so that version 1's code can be used as it is


def judge(d, rng):
    """{map: (table, verdicts)}. For the slope, how slow a level is = share of steps on which the copied people of that map act."""
    out = {}
    for l in V1.LAYOUTS:
        x = d[d.layout == l]; out[l] = V2.judge(x.assign(partner=x.partner.map(AS_V1)), rng, {k: share(l, n) for k, n in zip(V1.LEVELS, SLOW)})
    return out


def main(csv):
    d = pd.read_csv(csv); n = d.groupby(["layout", "ego", "partner", "ego_pos"]).size()
    assert len(n) == 3 * 4 * 4 * 2 and (n == 200).all() and set(d.partner) == set(AS_V1), "the run is not complete"
    pd.set_option("display.width", 170); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 300)
    t, ok = V2.job_rule(d); print("choice of work (8.1):", "ok" if ok else "NOT OK"); print(t.round(3).to_string())
    res, tabs = {"job_rule": ok}, []
    for l, (t, v) in judge(d, np.random.default_rng(SEED)).items():
        res[l] = v; tabs.append(t.assign(layout=l))
        print(f"\n================ {l}: judgement B {'PASS' if v['pass'] else 'NOT PASSED'}  {json.dumps(v)}")
        print(t[(t.item != "P1") | (t.ok == False)].round(3).to_string(index=False))  # noqa: E712
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(tabs).to_csv(OUT / "h3c.csv", index=False); (OUT / "h3c.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
