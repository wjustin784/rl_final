"""Judgement B of S3-A version 2: does the pool reward covering for a slow partner, and only that? (S3_METRICS.md 7.3)

  python -W ignore -m s3.v2.h3c results/s3a_v2_h3c_v1.csv

Same statistics, thresholds and control egos as version 1 (s3/h3c.py), restricted to the items for partners that are slow
on both sides. The slow levels are p = 0.730, 0.611, 0.491; the baseline partner is p = 0.947.
"""
import json, sys, zlib
import numpy as np, pandas as pd
from s3 import h3c as V1
from s3.check import wilson
from s3.v2.run import BASELINE
from s3.v2.validate import OUT

SEED = zlib.crc32(b"S3-v2-h3c-boot-v1")
SLOW = {"_s1": "near_0730", "_s2": "near_0611", "_s3": "near_0491"}
P = {l: int(n.split("_")[1]) / 1000 for l, n in SLOW.items()}
AS_V1 = {BASELINE: V1.NORMAL, **{n: "slow_both" + l for l, n in SLOW.items()}}     # so that version 1's code can be used as it is
LEVELS, POS, NEG, FLUID, NORMAL = V1.LEVELS, V1.POS, V1.ONION_ONLY, V1.FLUID, V1.NORMAL


def judge(d, rng, ps):
    """One map; partners carry version 1's names. Returns (table, verdicts)."""
    d = d[d.partner.isin([NORMAL] + ["slow_both" + l for l in LEVELS])]
    c, rows, v = V1.Cells(d, rng), [], {}

    def add(item, name, x, ok=None):
        s = V1.stat(x) if not np.isscalar(x) else dict(est=float(x), lo=np.nan, hi=np.nan)
        rows.append({**s, "item": item, "name": name, "ok": None if ok is None else bool(ok(s))})

    above, half = (lambda s: s["lo"] > 0), (lambda kind: lambda s: (s["hi"] - s["lo"]) / 2 <= V1.HALF[kind])
    for ego in V1.EGOS:
        for par in [NORMAL] + ["slow_both" + l for l in LEVELS]:
            g = d[(d.ego == ego) & (d.partner == par)]
            for role in ("ego", "par"):
                for pos in (0, 1):
                    h = g[g.ego_pos == pos]
                    add("P1", f"{ego} x {par} pos{pos} {role}", h[f"{role}_failed"].sum() / h[f"{role}_acted"].sum(), lambda s: s["est"] <= V1.FAIL_MAX)
        add("P2", ego, (d[(d.ego == ego) & (d.partner == NORMAL)].max_gap >= V1.STUCK_STEPS).mean(), lambda s: s["est"] <= V1.STUCK_MAX)
    for l in LEVELS:
        for ego in (POS, NEG):
            add("P3", f"r({ego}, slow_both{l})", c.r(ego, "slow_both" + l), half("r"))
        for ego in (POS, FLUID):
            add("P3", f"M3w({ego}, slow_both{l})", c.M3w(ego, "slow_both" + l), half("M3w"))
    add("P4", f"r({FLUID}, slow_both_s3)", c.r(FLUID, "slow_both_s3"), lambda s: s["est"] <= V1.P4_MAX)
    m2 = {l: c.r(POS, "slow_both" + l) - c.r(NEG, "slow_both" + l) for l in LEVELS}
    m3 = {l: c.M3w(POS, "slow_both" + l) - c.M3w(FLUID, "slow_both" + l) for l in LEVELS}
    for l in LEVELS:
        add("2", f"I_M2(slow_both{l}) vs {NEG}", m2[l], above)
        add("2 (A2)", f"I_M3'(slow_both{l})", m3[l], above)
    x = [ps[l] for l in LEVELS]
    add("4", "slope of I_M2, slow_both", V1.slope([m2[l] for l in LEVELS], x), above)
    add("4 (A2)", "slope of I_M3', slow_both", V1.slope([m3[l] for l in LEVELS], x), above)
    for ego in V1.EGOS:                                          # report only
        add("M1", f"score with the baseline partner, {ego}", c.mean(ego, NORMAL)[:, 0])
        for l in LEVELS:
            add("M1", f"score, {ego} x slow_both{l}", c.mean(ego, "slow_both" + l)[:, 0])
            add("M3w", f"M3w({ego}, slow_both{l})", c.M3w(ego, "slow_both" + l))
            add("r", f"r({ego}, slow_both{l})", c.r(ego, "slow_both" + l))
    t = pd.DataFrame(rows)[["item", "name", "est", "lo", "hi", "ok"]]
    for item in t[t.ok.notna()].item.unique():
        v[item] = bool(t[t.item == item].ok.astype(bool).all())
    v["preconditions"], v["checks"] = all(v[k] for k in ("P1", "P2", "P3", "P4")), all(v[k] for k in ("2", "2 (A2)", "4", "4 (A2)"))
    v["pass"] = v["preconditions"] and v["checks"]
    return t, v


def job_rule(d):
    """7.1: forced choices must all follow the script's rule; free choices must be 50 : 50 (95% interval inside 0.45-0.55)."""
    s = d.groupby("partner").sum(numeric_only=True); n = s.par_dec_11_onion + s.par_dec_11_soup; q = s.par_dec_11_onion / n
    lo, hi = zip(*[wilson(k, m) for k, m in zip(s.par_dec_11_onion, n)])
    t = pd.DataFrame(dict(free=n.astype(int), onion=q, lo=lo, hi=hi, forced=s.par_dec_10_onion + s.par_dec_10_soup + s.par_dec_01_onion + s.par_dec_01_soup + s.par_dec_00_onion + s.par_dec_00_soup,
                          forced_wrong=s.par_dec_10_soup + s.par_dec_01_onion + s.par_dec_00_soup))
    return t, bool(((t.lo >= .45) & (t.hi <= .55)).all() and (t.forced_wrong == 0).all())


def main(csv):
    d = pd.read_csv(csv); n = d.groupby(["layout", "ego", "partner", "ego_pos"]).size()
    assert len(n) == 3 * 4 * 4 * 2 and (n == 200).all(), "the run is not complete"
    pd.set_option("display.width", 170); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 300)
    t, ok = job_rule(d); print("job rule (7.1):", "ok" if ok else "NOT OK"); print(t.round(3).to_string())
    d["partner"] = d.partner.map(AS_V1); rng, res, tabs = np.random.default_rng(SEED), {"job_rule": ok}, []
    for l in V1.LAYOUTS:
        t, res[l] = judge(d[d.layout == l], rng, P); tabs.append(t.assign(layout=l))
        print(f"\n================ {l}: judgement B {'PASS' if res[l]['pass'] else 'NOT PASSED'}  {json.dumps(res[l])}")
        print(t[(t.item != "P1") | (t.ok == False)].round(3).to_string(index=False))  # noqa: E712
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(tabs).to_csv(OUT / "h3c.csv", index=False); (OUT / "h3c.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
