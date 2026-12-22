"""EXPLORATORY: does the covering test of judgement B still work when the partners stop as people do? (report only, writes nothing)

  python -W ignore -m s3.v2.rhythm_h3c results/s3a_closer_h3c_v1.csv

Same control egos, thresholds, statistics and number of games as judgement B (s3/v2/h3c.py); only the partners differ (s3/v2/rhythm.py):
  pau   speeds of version 2, stops as long as the long stops of slow people. Baseline p = 0.947.
  rhy   the whole rhythm of people, raw speed included. Baseline: the fastest ninth of people; slow: the three slowest ninths.
"""
import json, sys
import numpy as np, pandas as pd
from s3 import h3c as V1
from s3.v2 import h3c as J
from s3.v2.rhythm import COVER, FILE

if __name__ == "__main__":
    runs = {"version 2 (judgement B, as published)": (pd.read_csv("results/s3a_v2_h3c_v1.csv"), ("near_0947", "near_0730", "near_0611", "near_0491"))}
    d = pd.read_csv(sys.argv[1]); assert (d.groupby(["layout", "ego", "partner", "ego_pos"]).size() == 200).all() and len(d) == 2 * 4 * 4 * 2 * 3 * 200, "the run is not complete"
    runs["pau: stops as long as those of slow people"], runs["rhy: the whole rhythm of people"] = (d, COVER["pau"]), (d, COVER["rhy"])
    ninths = json.loads(FILE.read_text())["ninths"]; f = lambda r: f"{r.est:.3f} [{r.lo:.3f}, {r.hi:.3f}]" + ("" if r.ok else "  <- not above 0")
    for name, (x, nm) in runs.items():
        x = x[x.partner.isin(nm)].assign(partner=lambda t: t.partner.map(dict(zip(nm, [V1.NORMAL] + ["slow_both" + l for l in V1.LEVELS])))); rng = np.random.default_rng(J.SEED); print(f"\n######## {name}: script errors {int(x.par_failed.sum() + x.ego_failed.sum())}")
        for l in V1.LAYOUTS:
            share = lambda n: np.mean([s.count("1") / len(s) for s in ninths[l][int(n[4:]) - 1]]) if n.startswith("rhy") else int(n.split("_")[1]) / 1000
            t, v = J.judge(x[x.layout == l], rng, {k: share(n) for k, n in zip(V1.LEVELS, nm[1:])}); g = lambda item: list(t[t.item == item].itertuples()); bad = t[(t.ok == False) & t.item.str.startswith("P")]  # noqa: E712
            print(f"{l}: {'PASS' if v['pass'] else 'not passed'} | preconditions {'ok' if v['preconditions'] else 'NOT ok: ' + '; '.join(f'{r.item} {r.name_} {r.est:.3f}' for r in bad.rename(columns=dict(name='name_')).itertuples())}")
            print("    score advantage, slower and slower:    " + " / ".join(f(r) for r in g("2"))); print("    workload advantage, slower and slower: " + " / ".join(f(r) for r in g("2 (A2)"))); print("    grows as the partner slows: score " + f(g("4")[0]) + ", workload " + f(g("4 (A2)")[0]))
