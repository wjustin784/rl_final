"""python -W ignore -m s3.v2.test_partners"""
import numpy as np
from s3.rollout import Action, Safe, build, play
from s3.v2.partners import PacedPartner, make
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Direction
LAYOUTS = ("random1", "random3", "unident_s")


def games(partner, lay, pos, seed, n=6, ego="normal_partner"):
    pair = [build(ego), Safe(partner)]
    return list(log for log, _ in play(lay, pair if pos == 0 else pair[::-1], seed, n))


def same(a, b):
    return all(np.array_equal(x.pos, y.pos) and np.array_equal(x.held, y.held) and x.reward == y.reward for x, y in zip(a, b))


def test_raw_is_version_one():
    from s3 import partners as v1
    for lay in LAYOUTS:
        assert same(games(make("raw_0561", 5), lay, 1, 11), games(v1.SlowPartner(.561, .561, 5), lay, 1, 11))


def test_only_the_random_rule_changed():
    """With the rule forced to ZSC-Eval's own condition, the new class plays the same games as the plain wrapper."""
    class Old(PacedPartner):
        def _unfidget(self, mdp, state, i):
            return self._script(mdp, state, i)
    for lay in LAYOUTS:
        for pos in (0, 1):
            assert same(games(Old(1.0, 5), lay, pos, 21), games(make("raw_1000", 5), lay, pos, 21))


def test_random_moves_only_when_blocked():
    """Every random move comes after three walking attempts that did not change the cell."""
    for lay in LAYOUTS:
        for name in ("v2_1000", "v2_0611"):
            p = make(name, 3); seen = []
            plain = p._unfidget
            def spy(mdp, st, i, plain=plain, p=p):
                before = p.fired; a = plain(mdp, st, i); seen.append((st.players[i].position, a, p.fired > before)); return a
            p.inner.step = spy
            floor = None
            for log in games(p, lay, 1, 31, 8):
                steps = seen[:]; seen.clear()
                from s3 import metrics as M
                for k, (cell, a, fired) in enumerate(steps):
                    if fired and not steps[k - 1][2]:
                        assert k >= 3 and all(c == cell and b in Direction.ALL_DIRECTIONS for c, b, _ in steps[k - 3:k]), (lay, name, k, steps[k - 4:k + 1])


def test_speed_follows_p():
    for lay in LAYOUTS:
        for p in (0.5, 0.8):
            acted = np.concatenate([log.acted[:, 0] for log in games(make(f"v2_{int(p * 1000):04d}", 9), lay, 1, 41, 20)])
            assert abs(acted.mean() - p) < 0.02, (lay, p, acted.mean())


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
