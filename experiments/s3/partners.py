"""S3 A-class partners: the balanced script, slowed down on one side or on both (S3_METRICS.md 4.4, 5).

`python -m s3.partners` (from experiments/) writes s3/pool.json once, from the calibration result.
Importing this module registers normal_partner, slow_soup_s1..s3, slow_onion_s1..s3 and slow_both_s1..s3
with ZSC-Eval's script table (through harness.SafeAgent, like every other scripted partner).
"""
import json
import random
from pathlib import Path

import harness as H
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
from zsceval.envs.overcooked.script_agent import script_agent as sa
from zsceval.envs.overcooked.script_agent import utils as su

HERE = Path(__file__).parent
POOL = HERE / "pool.json"
BASE_SCRIPT = "place_onion_and_deliver_soup"
ONION_JOB, SOUP_JOB = "pickup_onion_and_place_in_pot", "pickup_soup_and_deliver"
SIDES = {"slow_soup": "D", "slow_onion": "O", "slow_both": "OD"}
LEVELS = ("_s1", "_s2", "_s3")


def _peek_seed():
    """A number that follows the global seed without using up any of its random draws."""
    r = random.Random()
    r.setstate(random.getstate())
    return r.getrandbits(64)


class SlowPartner:
    """The balanced script, but on a slow side each step is taken only with probability p (else STAY).

    Nothing about WHAT to do is changed. With p = 1 on both sides the game is identical, step by step, to
    the plain script under the same seed (test_partners.py).

    The side is decided before acting: by the object in hand, or, with an empty hand, by the job the script
    would do now. If the last job is finished, the script's own random draw is made early and kept in
    `next_job` until the script asks for it, so every job is still drawn exactly once.
    """

    def __init__(self, p_onion=1.0, p_soup=1.0, seed=None):
        self.p = {"O": p_onion, "D": p_soup}
        self.rng = random.Random(_peek_seed() if seed is None else seed)
        self.inner = sa.SCRIPT_AGENTS_BASE[BASE_SCRIPT]()
        self._draw = self.inner.make_new_period
        self.inner.make_new_period = self._next_job
        self.next_job = None

    def _next_job(self, i=None):
        if i is None and self.next_job is not None:
            job, self.next_job = self.next_job, None
            return job
        return self._draw(i)

    def reset(self, mdp, state, player_idx):
        self.next_job = None
        self.inner.reset(mdp, state, player_idx)
        self.unchecked = True    # the current job has not been through the script's forced-switch check yet
        self.acted, self.side = True, None
        self.decisions = []      # (can place onion, can deliver soup, job) at each job's first check

    @staticmethod
    def _forced(job, can_onion, can_soup):
        """The script's forced-switch rule: (job afterwards, whether a fresh job was started)."""
        changed = False
        if job == ONION_JOB and not can_onion:
            job, changed = SOUP_JOB, True
        if job == SOUP_JOB and not can_soup:
            job, changed = ONION_JOB, True
        return job, changed

    def step(self, mdp, state, player_idx):
        held = state.players[player_idx].held_object
        held = held.name if held is not None else None
        can_onion = su.exists(mdp, state, player_idx, terrain_type="P", obj=["empty", "unfull_soup"])
        can_soup = held == "soup" or su.exists(mdp, state, player_idx, terrain_type="P", obj=["soup", "cooking_soup"])
        job, fresh = self._forced(self.inner._current_period_name, can_onion, can_soup)
        draws = not fresh and self.inner._current_period.done(mdp, state, player_idx)
        if draws and self.next_job is None:
            self.next_job = self._draw(None)
        if held is not None:
            self.side = "O" if held == "onion" else "D"
        else:
            if draws:
                job = self._forced(self.next_job[0], can_onion, can_soup)[0]
            self.side = "O" if job == ONION_JOB else "D"

        p = self.p[self.side]
        self.acted = p >= 1 or self.rng.random() < p
        if not self.acted:
            return Action.STAY
        first_check, self.unchecked = self.unchecked or fresh, draws
        a = self.inner.step(mdp, state, player_idx)
        if first_check and not draws:
            self.decisions.append((can_onion, can_soup, self.inner._current_period_name))
        return a


def partner_names():
    return ["normal_partner"] + [k + l for k in SIDES for l in LEVELS]


def make(name, seed=None):
    if name == "normal_partner":
        return sa.SCRIPT_AGENTS_BASE[BASE_SCRIPT]()
    kind, level = name[:-3], name[-3:]
    p = json.loads(POOL.read_text())["p"][kind][level]
    return SlowPartner(p if "O" in SIDES[kind] else 1.0, p if "D" in SIDES[kind] else 1.0, seed)


def register():
    for name in partner_names():
        H.SCRIPTED[name] = lambda name=name: make(name)
        sa.SCRIPT_AGENTS[name] = lambda name=name: H.SafeAgent(make(name))


if POOL.exists():
    register()


def lock_pool():
    from s3.h3a import BASE, LOCK
    res = json.loads((BASE / "h3a_main.json").read_text())   # v1.3; v1.4 keeps the pool
    pool = dict(source="results/analysis/s3a/h3a_main.json", locked_after=json.loads(LOCK.read_text().splitlines()[-1])["time"],
                rule="_s1 = upper end of the 95% interval of rho, _s2 = rho, _s3 = lower end; capped at 1",
                p={k: {l: round(res["rho"][k]["p"][l], 4) for l in LEVELS} for k in SIDES},
                S3A_slow=[k + l for k, use in (("slow_onion", "O" in res["sides"]["A1"]), ("slow_soup", "D" in res["sides"]["A1"]),
                                                ("slow_both", res["sides"]["A2"])) if use for l in LEVELS])
    print(json.dumps(pool, indent=1))
    if POOL.exists():
        print("pool.json already exists;", "identical" if json.loads(POOL.read_text()) == pool else "DIFFERENT, not overwritten")
    else:
        POOL.write_text(json.dumps(pool, indent=1) + "\n")
        print("wrote", POOL)


if __name__ == "__main__":
    lock_pool()
