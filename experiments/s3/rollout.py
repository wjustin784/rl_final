"""Scripted-vs-scripted games in ZSC-Eval's old Overcooked MDP, with the S3 step log.

Same dynamics as harness.run_pair (same MDP, same order of agent calls, same seeds give the same games,
see test_partners.py), but without building observations, so it is several times faster.
"""
import random

import numpy as np

import harness as H
import s3.partners  # noqa: F401  registers the S3 partners by name
from s3.steplog import Recorder
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from zsceval.envs.overcooked.script_agent import script_agent as sa
from zsceval.envs.overcooked.script_agent import utils as su

_plain_bfs, _paths = su.bfs, {}


def _cached_bfs(mdp, state, player_idx, move_mask=None):
    """The scripts' path search depends only on the map and the two positions, so remember it."""
    if move_mask is not None:
        return _plain_bfs(mdp, state, player_idx, move_mask)
    key = (mdp.layout_name, state.players[player_idx].position, state.players[1 - player_idx].position)
    if key not in _paths:
        _paths[key] = _plain_bfs(mdp, state, player_idx)
    return _paths[key]


su.bfs = _cached_bfs  # in memory only; the ZSC-Eval files are not touched


class Safe(H.SafeAgent):
    """harness.SafeAgent with its own failure counter, needed for P1 (per agent, not per process)."""

    def __init__(self, inner):
        super().__init__(inner)
        self.failed = 0

    def step(self, mdp, state, player_idx):
        before = H.SafeAgent.failures
        a = super().step(mdp, state, player_idx)
        self.failed += H.SafeAgent.failures - before
        return a


def build(name):
    """A scripted agent by its registered name, with the counting wrapper on the outside."""
    a = sa.SCRIPT_AGENTS[name]()
    return Safe(a.inner) if isinstance(a, H.SafeAgent) else Safe(a)


def play(layout, agents, seed, n_episodes, slow_seed=None):
    """Yield (StepLog, agents) per episode. agents: two `build` results or two names (index = player)."""
    random.seed(seed)
    np.random.seed(seed)
    agents = [build(a) if isinstance(a, str) else a for a in agents]
    for k, a in enumerate(agents):
        if slow_seed is not None and hasattr(a.inner, "rng"):
            a.inner.rng = random.Random(slow_seed + k)
    random.seed(seed)
    np.random.seed(seed)
    for _ in range(n_episodes):
        mdp = OvercookedGridworld.from_layout_name(layout)
        st = mdp.get_standard_start_state()
        for k, a in enumerate(agents):
            a.failed = 0
            a.reset(mdp, st, k)
        rec, reward, judged = Recorder(layout, mdp), 0, []
        rec.state(st)
        for _ in range(H.EPISODE_LENGTH):
            joint = tuple(a.step(mdp, st, k) for k, a in enumerate(agents))
            judged.append([getattr(a.inner, "side", None) for a in agents])
            st, info = mdp.get_state_transition(st, joint)
            rec.step(joint, info["shaped_info_by_agent"], [getattr(a.inner, "acted", True) for a in agents])
            rec.state(st)
            reward += sum(info["sparse_reward_by_agent"])
        log = rec.finish()
        log.reward, log.judged = reward, judged
        log.failed = [a.failed for a in agents]
        yield log, agents
