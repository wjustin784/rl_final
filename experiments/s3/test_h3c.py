"""Checks for s3/h3c.py on made-up games with known answers. Run from experiments/:  python -m s3.test_h3c"""
import json
import sys

import numpy as np
import pandas as pd

from s3 import h3c
from s3.partners import POOL, partner_names

PS = json.loads(POOL.read_text())["p"]


def fake(rng, cover=True, n=200):
    """`does both` moves to the slow side and loses little score; the others never move."""
    rows = []
    for ego in h3c.EGOS:
        for par in partner_names():
            kind, lev = (None, None) if par == "normal_partner" else (par[:-3], par[-3:])
            slow = 0.0 if kind is None else np.log(1 / PS[kind][lev])  # 0.2 .. 0.8
            for pos in (0, 1):
                moves = cover and ego == h3c.POS
                base = {h3c.POS: 10, h3c.ONION_ONLY: 6, h3c.SERVE_ONLY: 6, h3c.FLUID: 8}[ego]
                loss = {h3c.POS: 0.25 if moves else 0.8, h3c.FLUID: 0.8}.get(ego, 0.8)
                # the onions-only ego already covers a partner that is slow on onions, so it loses as little as POS
                if ego == h3c.ONION_ONLY and kind == "slow_onion":
                    loss = 0.25
                soups = rng.poisson(base * np.exp(-loss * slow), n)
                f_d = {h3c.POS: 0.5, h3c.ONION_ONLY: 0.0, h3c.SERVE_ONLY: 1.0, h3c.FLUID: 0.5}[ego]
                if moves and kind in ("slow_soup", "slow_onion"):
                    f_d += 0.3 * slow * (1 if kind == "slow_soup" else -1)
                td = np.clip(np.round(380 * f_d + rng.normal(0, 25, n) * (0 < f_d < 1)), 0, 380)
                work = rng.poisson((5 * (1 + 0.4 * slow) if moves and kind == "slow_both" else 5 * np.exp(-0.3 * slow)), n)
                rows.append(pd.DataFrame(dict(
                    ego=ego, partner=par, ego_pos=pos, reward=20 * soups, max_gap=rng.integers(5, 30, n),
                    ego_T_O=380 - td, ego_T_D=td, ego_N_O=np.maximum(1, (380 - td) // 15), ego_N_D=np.maximum(1, td // 30),
                    ego_PLACEMENT_IN_POT=0, ego_delivery=work, ego_failed=0, ego_acted=400, par_failed=0, par_acted=400)))
    return pd.concat(rows, ignore_index=True)


def test_pass_when_covering():
    t, v = h3c.judge(fake(np.random.default_rng(0)), np.random.default_rng(1), PS)
    assert v["pass"], (v, t[t.ok == False])  # noqa: E712


def test_fail_without_covering():
    t, v = h3c.judge(fake(np.random.default_rng(0), cover=False), np.random.default_rng(1), PS)
    assert not v["1"] and not v["2"] and not v["checks"], v


def test_numbers():
    d = fake(np.random.default_rng(0))
    c = h3c.Cells(d, np.random.default_rng(1))
    g = lambda e, p: d[(d.ego == e) & (d.partner == p)]
    e, p = h3c.POS, "slow_soup_s3"
    assert np.isclose(c.r(e, p)[0], g(e, p).reward.mean() / g(e, "normal_partner").reward.mean())
    f = lambda x: x.ego_T_D.sum() / (x.ego_T_O.sum() + x.ego_T_D.sum())
    assert np.isclose(c.M3(e, "slow_soup", "_s3")[0], f(g(e, p)) - f(g(e, "normal_partner")))
    assert np.isnan(c.M3(h3c.ONION_ONLY, "slow_onion", "_s1")).all()  # already always on that side
    n, dur = c.split(e, p)
    lf = lambda x: np.log(f(x) / (1 - f(x)))
    assert np.isclose(n[0] + dur[0], lf(g(e, p)) - lf(g(e, "normal_partner")))
    # OLS slope against numpy
    x = [0.3, 0.5, 0.9]
    assert np.isclose(h3c.slope([np.array([v]) for v in (1.0, 2.0, 2.5)], [np.exp(-v) for v in x])[0], np.polyfit(x, (1.0, 2.0, 2.5), 1)[0])


def test_preconditions():
    d = fake(np.random.default_rng(0))
    rng = lambda: np.random.default_rng(1)
    bad = d.copy(); s = (bad.ego == h3c.FLUID) & (bad.partner == "slow_both_s1") & (bad.ego_pos == 1)
    bad.loc[s, "par_failed"] = 5
    assert not h3c.judge(bad, rng(), PS)[1]["P1"]
    bad = d.copy(); s = np.nonzero(((bad.ego == h3c.SERVE_ONLY) & (bad.partner == "normal_partner")).values)[0]
    bad.loc[s[:50], "max_gap"] = 60
    assert not h3c.judge(bad, rng(), PS)[1]["P2"]
    small = d.groupby(["ego", "partner", "ego_pos"]).head(15)
    assert not h3c.judge(small, rng(), PS)[1]["P3"]


def main():
    fns = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in fns:
        try:
            f()
            print("ok   ", n, flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            bad += 1
            print("FAIL ", n, repr(e)[:600])
            traceback.print_exc()
    print(f"{len(fns) - bad}/{len(fns)} passed")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
