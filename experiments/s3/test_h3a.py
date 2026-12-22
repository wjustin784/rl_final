"""Checks for s3/h3a.py on simulated players with known speed, plus the STAY-ratio ICC check.

Run from experiments/:  python -m s3.test_h3a     (never computes a speed result on human data)
"""
import collections
import sys

import numpy as np
import pandas as pd

from s3 import h3a
from s3.stats import icc1

LAYS = h3a.LAYOUTS


def simulate(rng, speed, n_pairs=18, games=LAYS, n_on=24, n_di=8):
    """speed(pid) -> (p_onion, p_dish): the chance that a free step is an effective one, so m = p."""
    rows = []
    for k in range(n_pairs):
        pair = (2 * k, 2 * k + 1)
        for g, lay in enumerate(games):
            for pid in pair:
                p = dict(zip("OD", speed(pid)))
                for x, n in (("O", rng.poisson(n_on)), ("D", rng.poisson(n_di))):
                    for num in range(1, n + 1):
                        L = int(rng.integers(6, 15) if x == "O" else rng.integers(10, 19))
                        mv = L + int(rng.binomial(4, 0.2))
                        wo = int(rng.negative_binomial(mv, p[x]))
                        wp, wc = (int(rng.integers(0, 8)) if x == "D" else 0), int(rng.binomial(3, 0.2))
                        split = rng.multinomial(wo, [0.8, 0.15, 0.05])
                        rows.append(dict(layout=lay, trial=100 * g + k, pair=pair, pid=pid, side=x, num=num,
                                         seg=min(2, (num - 1) * 3 // max(n, 1)), nseg=3, L=L, M=mv,
                                         T=mv + wo + wp + wc, W_pot=wp, W_coll=wc,
                                         W_stay=int(split[0]), W_wall=int(split[1]), W_int=int(split[2])))
    return pd.DataFrame(rows)


def test_contrast_matches_naive():
    rng = np.random.default_rng(1)
    u = h3a.unit_table(simulate(rng, lambda pid: (0.3 + 0.015 * pid, 0.3 + 0.01 * pid)))
    cols = ["log_m_O", "log_m_D", "log_m", "log_LT"]
    u.loc[u.index[::7], "log_m_D"] = np.nan
    w = h3a.pair_weights(u, sorted(u.pair.unique()), 40, rng)
    fast = h3a.contrast(u, cols, w)
    for r in range(len(w)):
        per = collections.defaultdict(list)
        for li, lay in enumerate(LAYS):
            d = u.loc[np.repeat(u.index, w[r])]
            d = d[d.layout == lay].sort_values("group_LT", kind="stable")
            k = len(d) // 3
            for c in cols:
                v = d[c].iloc[:k].mean() - d[c].iloc[len(d) - k:].mean()
                per[c].append(v)
                assert np.isclose(fast[c][r, li], v, equal_nan=True), (r, lay, c)
        for c in cols:
            assert np.isclose(fast[c][r, -1], np.nanmean(per[c])), (r, c)


def test_recovers_known_ratio():
    # 12 slow, 12 middle, 12 fast players; slow ones are slow on both sides -> A2 and rho = 0.3 / 0.6
    rng = np.random.default_rng(2)
    tier = lambda pid: (0.3, 0.42, 0.6)[(pid // 2) % 3]
    sub = simulate(rng, lambda pid: (tier(pid), tier(pid)))
    u = h3a.unit_table(sub)
    _, res, rho = h3a.test_sides(u, sorted(u.pair.unique()), rng)
    assert res["A2"] and res["A1"] == [], res
    for k in ("slow_onion", "slow_soup", "slow_both"):
        assert abs(rho[k]["rho"] - 0.5) < 0.05 and rho[k]["lo"] < 0.5 < rho[k]["hi"] + 0.02, (k, rho[k])
    _, dec = h3a.decomposition(u, sorted(u.pair.unique()), rng)
    assert dec["speed_is_main"] and abs(dec["sum_check"]) < 1e-9
    assert abs(sum(dec["extra_idle_share"].values()) - 1) < 1e-9 and abs(dec["extra_idle_share"]["stay"] - 0.8) < 0.05


def test_finds_the_slow_side():
    for side in "OD":
        rng = np.random.default_rng(3)
        # everyone equal on one side; the weak third is twice as slow on the other
        slow = lambda pid: 0.25 if (pid // 2) % 3 == 0 else 0.5
        sub = simulate(rng, (lambda pid: (slow(pid), 0.5)) if side == "O" else (lambda pid: (0.5, slow(pid))),
                       n_on=24, n_di=16)
        u = h3a.unit_table(sub)
        _, res, _ = h3a.test_sides(u, sorted(u.pair.unique()), rng)
        assert res["A1"] == [side] and not res["A2"], (side, res)


def test_no_false_alarm():
    # all players identical: grouping on odd subtasks must not create a difference on even ones
    old, h3a.B = h3a.B, 400
    try:
        hits, deltas, n = collections.Counter(), [], 60
        for s in range(n):
            rng = np.random.default_rng(1000 + s)
            u = h3a.unit_table(simulate(rng, lambda pid: (0.45, 0.45), n_pairs=9))
            _, res, rho = h3a.test_sides(u, sorted(u.pair.unique()), rng)
            hits["A1"] += bool(res["A1"]); hits["A2"] += res["A2"]
            deltas.append((res["delta_O"]["est"], res["delta_D"]["est"], np.log(rho["slow_both"]["rho"])))
        print(f"      null, {n} simulated experiments with 9 pairs: A1 {hits['A1']}, A2 {hits['A2']};"
              f" mean delta O/D/both {np.mean(deltas, 0).round(4)}")
        assert hits["A1"] <= 6 and hits["A2"] <= 3 and (np.abs(np.mean(deltas, 0)) < 0.02).all()
    finally:
        h3a.B = old


def test_icc():
    rng = np.random.default_rng(4)
    # balanced textbook case: true ICC 0.5
    g = np.repeat(np.arange(2000), 4)
    x = rng.normal(size=2000)[g] + rng.normal(size=8000)
    assert abs(icc1(x, g) - 0.5) < 0.03
    sub = simulate(rng, lambda pid: (0.3 + 0.01 * pid, 0.3 + 0.01 * pid))
    v = h3a.icc_values(sub)
    lay = pd.factorize(v.layout)[0]
    for col in ("m", "LT"):
        a = h3a.icc_pair(v.assign(copy_id=0), col)
        b = h3a.fast_icc(v[col].values, lay, v.pid.values, v.trial.values, pd.factorize(v.pair)[0])
        assert np.allclose(a, b), (a, b)
        # and for a resample with repeated pairs
        pairs = sorted(v.pair.unique()); pick = rng.integers(0, len(pairs), len(pairs))
        idx = np.concatenate([np.nonzero((v.pair == pairs[k]).values)[0] for k in pick])
        copy = np.concatenate([np.full((v.pair == pairs[k]).sum(), c) for c, k in enumerate(pick)])
        a = h3a.icc_pair(v.iloc[idx].reset_index(drop=True).assign(copy_id=copy), col)
        b = h3a.fast_icc(v[col].values[idx], lay[idx], v.pid.values[idx], v.trial.values[idx], copy)
        assert np.allclose(a, b), (a, b)


def test_icc_reproduces_stay_ratio():
    """S3_IMPLEMENTATION 3.4: 0.59 (36 players, 160 records) and 0.54 (18 pairs, 80 records) on five maps."""
    from s3.replay import load_hh
    from s3.split import STAY_MAX, stay_ratios
    rows = [r for r in stay_ratios(load_hh()) if max(r[3]) <= STAY_MAX]
    c = collections.Counter(tuple(sorted(p)) for _, _, p, _ in rows)
    v = pd.DataFrame([dict(layout=l, trial=t, pair=tuple(sorted(p)), pid=p[i], stay=r[i], copy_id=0)
                      for l, t, p, r in rows if c[tuple(sorted(p))] >= 2 for i in (0, 1)])
    player, gap = h3a.icc_pair(v, "stay")
    print(f"      STAY ratio: player {player:.4f} ({v.pid.nunique()} players, {len(v)} records),"
          f" pair gap {gap:.4f} ({v.pair.nunique()} pairs, {len(v) // 2} records)")
    assert (v.pid.nunique(), len(v), v.pair.nunique()) == (36, 160, 18)
    assert round(player, 2) == 0.59 and round(gap, 2) == 0.54


def test_within_game():
    rng = np.random.default_rng(5)
    sub = simulate(rng, lambda pid: (0.5, 0.5), n_on=40, n_di=14)
    last = sub.seg == 2  # make the last segment faster by removing 60% of the idle steps
    cut = (sub.W_stay[last] * 0.6).astype(int)
    sub.loc[last, "W_stay"] -= cut; sub.loc[last, "T"] -= cut
    t = h3a.within_game(sub, sorted(sub.pair.unique()), rng)
    r = t[(t.metric == "log_m") & (t.layout == "average")].iloc[0]
    assert r.lo > 0.2, r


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
            print("FAIL ", n, repr(e))
            traceback.print_exc()
    print(f"{len(fns) - bad}/{len(fns)} passed")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
