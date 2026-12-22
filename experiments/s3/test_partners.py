"""Checks for s3/partners.py and s3/rollout.py. Run from experiments/:  python -m s3.test_partners"""
import sys
import time

import numpy as np

import harness as H
from s3 import metrics as M
from s3.partners import SlowPartner, make, partner_names
from s3.rollout import Safe, _cached_bfs, _plain_bfs, build, play, su
from s3.steplog import EV, STAY
from s3.test_metrics import check_invariants
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS, OvercookedGridworld, PlayerState

LAYOUTS = ("random1", "random3", "unident_s")


def test_same_games_as_harness():
    """The fast simulator reproduces harness.run_pair (the full ZSC-Eval env) game by game."""
    n = 0
    for lay in LAYOUTS:
        for a, b in (("normal_partner", "normal_partner"), ("fluid_q0.45", "normal_partner"),
                     ("probe_fixed_onion", "deliver_soup")):
            for pos in (0, 1):
                su.bfs = _plain_bfs
                full = H.run_pair(lay, dict(script=a), dict(script=b), pos, 2, seed=11 + pos)
                su.bfs = _cached_bfs
                names = (a, b) if pos == 0 else (b, a)
                for row, (log, _) in zip(full, play(lay, names, 11 + pos, 2)):
                    assert row["reward"] == log.reward, (lay, a, b, pos)
                    for role, p in (("ego", pos), ("partner", 1 - pos)):
                        for k in EV:
                            assert row[f"{role}_{k}"] == (log.ev[:, p] == EV[k]).sum(), (lay, a, b, role, k)
                        assert row[f"{role}_STAY"] == (log.act[:, p] == STAY).sum()
                    n += 1
    print(f"      {n} games identical to harness.run_pair ({len(SHAPED_INFOS)} counters, {len(EV) + 1} compared)")


def test_cached_paths():
    """The remembered path search gives the same games as the original one, and is never modified."""
    from s3 import rollout as R
    n = 0
    for lay in LAYOUTS:
        for pair in (["normal_partner", "slow_both_s2"], ["fluid_q0.45", "probe_fixed_onion"]):
            R.su.bfs = R._plain_bfs
            try:
                a = list(play(lay, pair, 21, 4, slow_seed=5))
            finally:
                R.su.bfs = R._cached_bfs
            b = list(play(lay, pair, 21, 4, slow_seed=5))
            for (x, _), (y, _) in zip(a, b):
                assert (x.pos == y.pos).all() and (x.act == y.act).all() and x.reward == y.reward
                n += 1
        mdp = OvercookedGridworld.from_layout_name(lay)
        for (name, p0, p1), (dist, path) in R._paths.items():
            if name == lay:
                st = mdp.get_standard_start_state()
                st.players = (PlayerState(p0, (0, 1)), PlayerState(p1, (0, 1)))
                d, q = R._plain_bfs(mdp, st, 0)
                assert (d == dist).all() and q == path
    print(f"      {n} games identical, {len(R._paths)} remembered searches unchanged")


def test_p1_is_the_plain_script():
    """With p = 1 the wrapper changes nothing: every step of every game is the same."""
    n = 0
    for lay in LAYOUTS:
        for ego in ("normal_partner", "fluid_q0.45", "deliver_soup", "probe_fixed_onion"):
            for pos in (0, 1):
                def pair(partner):
                    return [build(ego), partner] if pos == 0 else [partner, build(ego)]
                # list(): both runs use the global random state, so one must finish before the other starts
                plain = list(play(lay, pair(Safe(make("normal_partner"))), 100 + pos, 3))
                wrapped = list(play(lay, pair(Safe(SlowPartner(1.0, 1.0))), 100 + pos, 3))
                for (a, _), (b, _) in zip(plain, wrapped):
                    for k in ("pos", "ori", "held", "pot", "act", "ev"):
                        assert (getattr(a, k) == getattr(b, k)).all(), (lay, ego, pos, k)
                    n += 1
    print(f"      {n} games identical step by step")


def test_slow_steps():
    """No inserted STAY on a side judged not slow; on the slow side the script acts about p of the time."""
    for name in partner_names()[1:]:
        kind, inserted, acted = name[:-3], {"O": 0, "D": 0}, {"O": 0, "D": 0}
        for lay in LAYOUTS:
            for log, (_, partner) in play(lay, ["fluid_q0.45", name], 7, 4):
                check_invariants(log)
                assert (log.act[~log.acted] == STAY).all() and log.acted[:, 0].all()
                for t in range(log.T):
                    s = log.judged[t][1]
                    acted[s] += log.acted[t, 1]; inserted[s] += not log.acted[t, 1]
        p = partner.inner.p
        for s in "OD":
            if p[s] == 1:
                assert inserted[s] == 0, (name, inserted)
            else:
                rate, n = acted[s] / (acted[s] + inserted[s]), acted[s] + inserted[s]
                assert abs(rate - p[s]) < 4 * np.sqrt(p[s] * (1 - p[s]) / n), (name, s, rate, p[s])


def test_decision_rule():
    """The script's rule, read off the script itself: forced when only one job is possible, else 50/50."""
    for name in ("normal", "slow_both_s3", "slow_onion_s3"):
        n = {}
        for lay in LAYOUTS:
            partner = Safe(SlowPartner(1.0, 1.0) if name == "normal" else make(name))
            for log, _ in play(lay, ["fluid_q0.45", partner], 3, 15):
                for o, s, job in partner.inner.decisions:
                    n.setdefault((o, s), []).append(job.startswith("pickup_onion"))
        assert all(n.get((True, False), [True])) and not any(n.get((False, True), [False])), name
        assert all(n.get((False, False), [True])), name
        both = np.mean(n[(True, True)])
        print(f"      {name}: jobs by (can onion, can soup) { {k: len(v) for k, v in n.items()} }, onion when both possible {both:.3f}")
        assert abs(both - 0.5) < 4 * 0.5 / np.sqrt(len(n[(True, True)]))


def test_speed_of_simulator():
    t = time.time()
    n = sum(1 for _ in play("random3", ["normal_partner", "slow_both_s2"], 0, 20))
    print(f"      {(time.time() - t) / n:.3f} s per game")


def test_failures_are_counted_per_agent():
    class Broken:
        def reset(self, *a): pass
        def step(self, *a): raise RuntimeError
    for log, _ in play("random1", [Safe(Broken()), "normal_partner"], 0, 1):
        assert log.failed[0] == 400 and log.failed[1] <= 2, log.failed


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
