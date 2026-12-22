"""Do the two judging programs give the right answer when it is known? Run before the formal data exist.

  python -W ignore -m s3.v2.test_judge
No number of version 2 is shown that S3_METRICS.md 附錄 C lists as "not seen yet".
"""
import json
import numpy as np, pandas as pd
from s3 import h3c as V1, test_h3c
from s3.h3a import LAYOUTS
from s3.v2 import h3c, validate as A


def test_ruler_passes_people_and_fails_others():
    """Half of the people against the other half passes about 95% of the time; people made 30% slower fail on speed only."""
    seg, _ = A.human_table(); rng = np.random.default_rng(0); ok = []
    for k in range(6):
        half = []
        for l in LAYOUTS:
            t = seg[seg.layout == l].unit.unique(); a = set(rng.choice(t, len(t) // 2, replace=False)); half.append(seg[(seg.layout == l) & seg.unit.isin(a)])
        ok.append(A.ruler(seg, pd.concat(half).assign(unit=lambda x: range(len(x))), seed=k).ok.mean())
    assert np.mean(ok) > .9, ok
    slow = A.ruler(seg, seg.assign(speed=seg.speed * .7, unit=range(len(seg)))).groupby("metric").ok.sum()
    assert slow["speed"] == 0 and slow["path"] == 3 and slow["efficiency"] == 3, slow


def test_human_reference():
    """The fast third averages 1 on both multiples (player-games), and three thirds cover every player-game once."""
    seg, game = A.human_table()
    for l in LAYOUTS:
        f = game[(game.layout == l) & (game.third == 2)]
        assert np.isclose(np.log(f.speed).mean(), 0) and np.isclose(np.log(f.efficiency).mean(), 0)
    assert game.third.notna().all() and seg.third.notna().mean() > .99


def test_agent_table():
    """Multiples of the p = 1 partner average 1; L/T = L/M x e x m; names listed twice count twice."""
    d = pd.read_csv("results/s3a_v2_pilot_rl_near.csv"); t = A.agent_table(d, "near_1000")
    b = t[t.partner == "near_1000"].groupby("layout")[["speed", "efficiency"]].mean()
    assert np.allclose(b, 1) and np.allclose(t.LT, t.LM * t.e * t.m, equal_nan=True)
    assert len(A.pick(t, ["near_1000", "near_1000"])) == 2 * (t.partner == "near_1000").sum()


def test_same_as_s2_ruler():
    """With the reference of s3/posthoc/s2_ruler.py (fast third, all subtasks) R gets the numbers computed there.

    7.2 takes the reference from the even subtasks only, because the odd ones were used to choose the fast third.
    """
    import contextlib, io, sys
    sys.path.insert(0, "s3/posthoc")
    with contextlib.redirect_stdout(io.StringIO()):
        import s2_ruler as Z
    d = pd.read_csv("results/s3a_h3b_v1.csv"); t = A.agent_table(d, "normal_partner"); t = t[t.partner != "normal_partner"]
    seg = A.human_table()[0]; seg["speed"] = seg.m / seg.layout.map(Z.ref)
    assert np.allclose(np.sort(seg.speed), np.sort(Z.h.speed)) and np.allclose(np.sort(seg.path), np.sort(Z.h.path))
    r = A.ruler(seg, t.assign(unit=range(len(t))), ["speed", "path"]).ratio.values
    assert np.all(np.abs(r / np.array([.66, .93, .93, 5.96, 3.04, 7.20]) - 1) < .08), r


def test_h3c_same_as_version_one():
    """On version 1's games the shared items give version 1's numbers."""
    d = pd.read_csv("results/s3a_h3c_v1.csv"); old = pd.read_csv("results/analysis/s3a/h3c_s3a_h3c_v1.csv").set_index(["layout", "item", "name"])
    ps = json.loads(V1.POOL.read_text())["p"]["slow_both"]; n = 0
    for l in LAYOUTS:
        t, _ = h3c.judge(d[d.layout == l], np.random.default_rng(3), ps)
        for r in t[t.ok.notna()].itertuples():
            k = (l, r.item, r.name if r.item != "4 (A2)" else r.name)
            if k in old.index:
                o = old.loc[k]; o = o if isinstance(o, pd.Series) else o.iloc[0]
                assert np.isclose(o.est, r.est), (k, o.est, r.est)
                assert np.isnan(r.lo) or abs(o.lo - r.lo) < .02 * max(1, abs(o.est) * 5), (k, o.lo, r.lo); n += 1
    assert n >= 3 * (16 * 2 + 4 + 12 + 1 + 6 + 2) - 3, n


def test_h3c_verdicts():
    ps = test_h3c.PS["slow_both"]
    assert h3c.judge(test_h3c.fake(np.random.default_rng(0)), np.random.default_rng(1), ps)[1]["pass"]
    assert not h3c.judge(test_h3c.fake(np.random.default_rng(0), cover=False), np.random.default_rng(1), ps)[1]["checks"]


def test_job_rule():
    k = [f"par_dec_{s}_{j}" for s in ("00", "01", "10", "11") for j in ("onion", "soup")]
    good = pd.DataFrame([dict(zip(k, (900, 0, 0, 400, 700, 0, 5020, 4980)), partner="x")]); assert h3c.job_rule(good)[1]
    assert not h3c.job_rule(good.assign(par_dec_10_soup=1))[1] and not h3c.job_rule(good.assign(par_dec_11_onion=6500))[1]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f) and k != "test_h3c":
            f(); print("ok", k, flush=True)
