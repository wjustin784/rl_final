"""H3c: does the S3 pool reward covering for a slow partner, and only that? (S3_METRICS.md section 2)

  python -m s3.h3c results/s3a_h3c_v1.csv

Uses scripted control egos only. Every map is judged on its own: preconditions P1-P4, then checks 1-4.
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from s3.h3a import BASE as OUT
from s3.partners import LEVELS, POOL, SIDES
from s3.stats import ci

B, SEED = 2000, zlib.crc32(b"S3-h3c-boot-v1")
LAYOUTS = ("random1", "random3", "unident_s")
POS, ONION_ONLY, SERVE_ONLY, FLUID, NORMAL = "normal_partner", "probe_fixed_onion", "deliver_soup", "fluid_q0.45", "normal_partner"
EGOS = (POS, ONION_ONLY, SERVE_ONLY, FLUID)
A1 = [(k, l) for k in ("slow_soup", "slow_onion") for l in LEVELS]
ALL = [(k, l) for k in SIDES for l in LEVELS]
SCORE_NEG = {"slow_soup": ONION_ONLY, "slow_both": ONION_ONLY, "slow_onion": SERVE_ONLY}
STUCK_STEPS, STUCK_MAX, FAIL_MAX = 50, 0.10, 0.01
HALF = {"r": 0.10, "M3": 0.05, "M3w": 0.10}
P4_MAX = 0.90


class Cells:
    """Bootstrapped cell means. Every quantity is an array: entry 0 is the estimate, 1..B the resamples."""

    def __init__(self, d, rng):
        self.m = {}
        for (ego, par, pos), g in d.groupby(["ego", "partner", "ego_pos"]):
            x = np.stack([g.reward, g.ego_T_O, g.ego_T_D, g.ego_N_O, g.ego_N_D,
                          g.ego_PLACEMENT_IN_POT / 3 + g.ego_delivery], 1).astype(float)
            idx = rng.integers(0, len(x), (B, len(x)))
            self.m[(ego, par, pos)] = np.concatenate([x.mean(0)[None], x[idx].mean(1)])

    def mean(self, ego, par):
        return (self.m[(ego, par, 0)] + self.m[(ego, par, 1)]) / 2

    def r(self, ego, par):
        base = self.mean(ego, NORMAL)[:, 0]
        return np.full(B + 1, np.nan) if base[0] < 20 else self.mean(ego, par)[:, 0] / base

    def f(self, ego, par, side):
        t = self.mean(ego, par)[:, 1:3]
        return t[:, "OD".index(side)] / t.sum(1)

    def M3(self, ego, kind, lev):
        side, par = SIDES[kind], kind + lev
        low = min(self.mean(ego, p)[0, 1:3].sum() for p in (par, NORMAL)) < 100
        if low or self.f(ego, NORMAL, side)[0] >= 0.95:
            return np.full(B + 1, np.nan)
        return self.f(ego, par, side) - self.f(ego, NORMAL, side)

    def M3w(self, ego, par):
        base = self.mean(ego, NORMAL)[:, 5]
        return np.full(B + 1, np.nan) if base[0] < 1 else self.mean(ego, par)[:, 5] / base

    def split(self, ego, par):
        """Change of logit f_D = change of log(N_D / N_O) + change of log(d_D / d_O)."""
        def parts(p):
            m = self.mean(ego, p)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(m[:, 4] / m[:, 3]), np.log((m[:, 2] / m[:, 4]) / (m[:, 1] / m[:, 3]))
        (n1, d1), (n0, d0) = parts(par), parts(NORMAL)
        return n1 - n0, d1 - d0


def stat(x):
    b = x[1:][np.isfinite(x[1:])]
    if not np.isfinite(x[0]) or len(b) < B * 0.99:
        return dict(est=float(x[0]), lo=np.nan, hi=np.nan)
    lo, hi = ci(b)
    return dict(est=float(x[0]), lo=float(lo), hi=float(hi))


def slope(values, ps):
    """OLS slope of the interaction on log(slowness) over the three levels."""
    x = np.log(1 / np.asarray(ps))
    x = x - x.mean()
    return (np.stack(values, 1) * x).sum(1) / (x ** 2).sum()


def judge(d, rng, ps):
    """One map. Returns (table of numbers, dict of verdicts)."""
    c, rows, v = Cells(d, rng), [], {}

    def add(item, name, x, ok=None):
        s = stat(x)
        s.update(item=item, name=name, ok=None if ok is None else bool(ok(s)))
        rows.append(s)
        return s

    above = lambda s: s["lo"] > 0            # "clearly above 0"
    covers = lambda s: s["lo"] <= 0 <= s["hi"]

    # ---- preconditions
    for ego in EGOS:
        for k, l in [("normal_partner", "")] + ALL:
            g = d[(d.ego == ego) & (d.partner == k + l)]
            for role in ("ego", "par"):
                for pos in (0, 1):
                    h = g[g.ego_pos == pos]
                    rate = h[f"{role}_failed"].sum() / h[f"{role}_acted"].sum()
                    rows.append(dict(item="P1", name=f"{ego} x {k + l} pos{pos} {role}", est=rate, lo=np.nan, hi=np.nan, ok=bool(rate <= FAIL_MAX)))
        stuck = (d[(d.ego == ego) & (d.partner == NORMAL)].max_gap >= STUCK_STEPS).mean()
        rows.append(dict(item="P2", name=ego, est=stuck, lo=np.nan, hi=np.nan, ok=bool(stuck <= STUCK_MAX)))
    half = lambda kind: (lambda s: (s["hi"] - s["lo"]) / 2 <= HALF[kind])
    for k, l in ALL:
        for ego in dict.fromkeys((POS, SCORE_NEG[k], ONION_ONLY)):
            add("P3", f"r({ego}, {k + l})", c.r(ego, k + l), half("r"))
        for ego in (POS, FLUID):
            if (k, l) in A1:
                add("P3", f"M3({ego}, {k + l})", c.M3(ego, k, l), half("M3"))
            else:
                add("P3", f"M3w({ego}, {k + l})", c.M3w(ego, k + l), half("M3w"))
    for k in SIDES:
        add("P4", f"r({FLUID}, {k}_s3)", c.r(FLUID, k + "_s3"), lambda s: s["est"] <= P4_MAX)

    # ---- checks
    i_m2 = {(k, l): c.r(POS, k + l) - c.r(SCORE_NEG[k], k + l) for k, l in ALL}
    i_mis = {l: c.r(POS, "slow_onion" + l) - c.r(ONION_ONLY, "slow_onion" + l) for l in LEVELS}
    i_m3 = {(k, l): c.M3(POS, k, l) - c.M3(FLUID, k, l) for k, l in A1}
    i_m3w = {l: c.M3w(POS, "slow_both" + l) - c.M3w(FLUID, "slow_both" + l) for l in LEVELS}
    for k, l in A1:
        add("1", f"M3(does both, {k + l})", c.M3(POS, k, l), above)
    for k, l in ALL:
        add("2", f"I_M2({k + l}) vs {SCORE_NEG[k]}", i_m2[(k, l)], above)
    for k, l in A1:
        add("2", f"I_M3({k + l})", i_m3[(k, l)], above)
    for l in LEVELS:
        add("2 (A2)", f"I_M3'(slow_both{l})", i_m3w[l], above)
        add("3a", f"I_M2(slow_onion{l}) vs {ONION_ONLY}", i_mis[l], covers)
        add("3a", f"I_M2(slow_soup{l}) - I_M2(slow_onion{l})", i_m2[("slow_soup", l)] - i_mis[l], above)
    for k in SIDES:
        add("4", f"slope of I_M2, {k}", slope([i_m2[(k, l)] for l in LEVELS], [ps[k][l] for l in LEVELS]), above)
    for k in ("slow_soup", "slow_onion"):
        add("4", f"slope of I_M3, {k}", slope([i_m3[(k, l)] for l in LEVELS], [ps[k][l] for l in LEVELS]), above)
    add("4 (A2)", "slope of I_M3', slow_both", slope([i_m3w[l] for l in LEVELS], [ps["slow_both"][l] for l in LEVELS]), above)

    # ---- report only
    for ego in EGOS:
        add("M1", f"score with normal partner, {ego}", c.mean(ego, NORMAL)[:, 0])
        add("f_D", f"dish-side share with normal partner, {ego}", c.f(ego, NORMAL, "D"))
        for k, l in ALL:
            add("M1", f"score, {ego} x {k + l}", c.mean(ego, k + l)[:, 0])
    for k, l in ALL:
        add("r", f"r({FLUID}, {k + l})", c.r(FLUID, k + l))
        n, dur = c.split(POS, k + l)
        add("5", f"choice term, {k + l}", n)
        add("5", f"duration term, {k + l}", dur)

    t = pd.DataFrame(rows)[["item", "name", "est", "lo", "hi", "ok"]]
    for item in t[t.ok.notna()].item.unique():
        v[item] = bool(t[(t.item == item)].ok.astype(bool).all())
    v["preconditions"] = all(v[k] for k in ("P1", "P2", "P3", "P4"))
    v["checks"] = all(x for k, x in v.items() if k[0] in "1234")
    v["pass"] = v["preconditions"] and v["checks"]
    return t, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    ps, res = json.loads(POOL.read_text())["p"], {}
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 160); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 70)
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = []
    for lay in LAYOUTS:
        t, res[lay] = judge(d[d.layout == lay], rng, ps)
        tabs.append(t.assign(layout=lay))
        print(f"\n================ {lay}: {json.dumps(res[lay])}")
        print(t[(t.item != "P1") | (t.ok == False)].round(3).to_string(index=False))  # noqa: E712
    pd.concat(tabs).to_csv(OUT / f"h3c_{Path(a.csv).stem}.csv", index=False)
    (OUT / f"h3c_{Path(a.csv).stem}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
