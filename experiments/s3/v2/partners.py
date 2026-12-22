"""S3-A version 2 (PILOT, not locked): partners whose speeds follow the whole human range, slow to fast.

What changes compared with version 1 (s3/partners.py):
  1. speeds: one partner per ninth of the human speed distribution (slow, middle and fast thirds, three each),
     instead of six partners placed around the slow third;
  2. every partner is slowed on both sides (no onion-only or soup-only partner);
  3. the base script moves at random only when the teammate blocks the way. ZSC-Eval's rule fires whenever the agent
     has stayed on one cell for three steps, so also while it waits for a soup or works at a counter.
What to do is still decided by ZSC-Eval's own script, and its files are not touched.

  4. (near_ only) it goes to the nearest onion, dish, soup, pot or counter. This is ZSC-Eval's own switch
     (script_period.py: "if True, find a random obj, otherwise the closest one"); its default is a random one.

Names: near_0611 = all four changes, p = 0.611; v2_0611 = without change 4; raw_0611 = the unchanged script (version 1).
"""
import harness as H
from s3.partners import ONION_JOB, SOUP_JOB, SlowPartner
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action, Direction
from zsceval.envs.overcooked.script_agent import script_agent as sa

BLOCKED = 3   # random moves start after this many blocked moves in a row (the script's own number)


class PacedPartner(SlowPartner):
    def __init__(self, p, seed=None):
        super().__init__(p, p, seed)
        self._script, self.inner.step = self.inner.step, self._unfidget

    def reset(self, mdp, state, i):
        self.blocked, self.last = 0, None     # blocked moves in a row; (cell, action) of the previous own step
        self.floor = set(mdp.get_valid_player_positions())
        self.fired = 0
        super().reset(mdp, state, i)

    def _unfidget(self, mdp, state, i):
        cell = state.players[i].position
        if self.last is not None:
            was, did = self.last
            if cell != was:
                self.blocked = 0
            elif did in Direction.ALL_DIRECTIONS and Action.move_in_direction(was, did) in self.floor:
                self.blocked += 1             # it tried to walk and did not move: the teammate is in the way
            elif self.blocked < BLOCKED:
                self.blocked = 0              # it turned, interacted or waited
        # the script adds one to this counter and moves at random from 3 on
        free = self.blocked < BLOCKED
        self.inner.stuck_time = 0 if free else 2
        self.fired += not free
        a = self._script(mdp, state, i)
        self.last = (cell, a)
        return a


class NearPartner(PacedPartner):
    def __init__(self, p, seed=None):
        super().__init__(p, seed)
        off = lambda *names: dict(prob=0.5, args=dict.fromkeys(names, False))
        self.inner.periods_config = {ONION_JOB: off("random_put", "random_pot", "random_onion"), SOUP_JOB: off("random_dish", "random_soup")}


def name_of(p, base="v2"):
    return f"{base}_{round(p * 1000):04d}"


def make(name, seed=None):
    base, p = name.split("_")
    p = int(p) / 1000
    return {"near": NearPartner, "v2": PacedPartner}[base](p, seed) if base != "raw" else SlowPartner(p, p, seed)


for _n in [name_of(k / 1000, b) for k in range(200, 1001) for b in ("near", "v2", "raw")]:
    H.SCRIPTED[_n] = lambda n=_n: make(n)
    sa.SCRIPT_AGENTS[_n] = lambda n=_n: H.SafeAgent(make(n))
