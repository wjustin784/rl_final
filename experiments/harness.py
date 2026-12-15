"""Minimal evaluation harness on top of ZSC-Eval.

Pairs one frozen ego policy with one partner (NN checkpoint or scripted bot)
in ZSC-Eval's own Overcooked env ("old" version, 400-step episodes) and
returns per-episode team reward plus per-agent event counts.
"""
import functools
import os
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
POOL = os.path.join(HERE, "external", "policy_pool")
os.environ.setdefault("POLICY_POOL", POOL)

import numpy as np
import torch

torch.set_num_threads(1)

from zsceval.config import get_config  # noqa: E402
from zsceval.overcooked_config import get_overcooked_args  # noqa: E402
from zsceval.envs.overcooked.Overcooked_Env import Overcooked  # noqa: E402
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action  # noqa: E402
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import SHAPED_INFOS  # noqa: E402
from zsceval.envs.overcooked.script_agent import script_agent as sa  # noqa: E402
from zsceval.algorithms.population.utils import EvalPolicy  # noqa: E402
from zsceval.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor  # noqa: E402
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld  # noqa: E402
from zsceval.envs.overcooked.overcooked_ai_py.planning.planners import MotionPlanner  # noqa: E402
from gym.spaces import Box, Discrete  # noqa: E402

EPISODE_LENGTH = 400


# --------------------------------------------------------------------------
# scripted partners (S2 convention / S3 capability / S4 non-stationary)
# --------------------------------------------------------------------------
class EpsilonAgent:
    """With prob eps take a uniformly random primitive action, else follow inner bot."""

    def __init__(self, inner, eps):
        self.inner, self.eps = inner, eps

    def reset(self, mdp, state, player_idx):
        self.inner.reset(mdp, state, player_idx)

    def step(self, mdp, state, player_idx):
        a = self.inner.step(mdp, state, player_idx)  # keep inner state machine advancing
        if random.random() < self.eps:
            return random.choice(Action.ALL_ACTIONS)
        return a


class SwitchAgent:
    """Follows bot A for the first `switch_t` steps, then bot B (mid-episode preference switch)."""

    def __init__(self, a, b, switch_t=200):
        self.a, self.b, self.switch_t = a, b, switch_t

    def reset(self, mdp, state, player_idx):
        self.t = 0
        self.a.reset(mdp, state, player_idx)

    def step(self, mdp, state, player_idx):
        self.t += 1
        if self.t == self.switch_t + 1:
            self.b.reset(mdp, state, player_idx)
        cur = self.a if self.t <= self.switch_t else self.b
        return cur.step(mdp, state, player_idx)


def noisy(p_onion):
    # ZSC-Eval's Noisy_Agent: on each new sub-task, choose "onion->pot" with prob p_onion,
    # otherwise "dish->soup->serve". noise_ratio=0 (no deliberate misplacement).
    # p must be strictly inside (0,1): the stock class divides by zero at the extremes.
    return sa.Noisy_Agent(onion_ratio=p_onion, soup_ratio=1 - p_onion, noise_ratio=0.0)


SCRIPTED = {
    # S2 convention: role preference (p = prob. of choosing the onion/pot sub-task)
    "bot_p0.1": lambda: noisy(0.1),
    "bot_p0.5": lambda: noisy(0.5),
    "bot_p0.9": lambda: noisy(0.9),
    # S3 capability: same balanced bot + random actions
    "bot_p0.5_eps0.1": lambda: EpsilonAgent(noisy(0.5), 0.1),
    "bot_p0.5_eps0.2": lambda: EpsilonAgent(noisy(0.5), 0.2),
    "bot_p0.5_eps0.4": lambda: EpsilonAgent(noisy(0.5), 0.4),
    # S4 non-stationary: switch preference at step 200 of 400
    "bot_switch_0.1to0.9": lambda: SwitchAgent(noisy(0.1), noisy(0.9)),
    "bot_switch_0.9to0.1": lambda: SwitchAgent(noisy(0.9), noisy(0.1)),
}
class SafeAgent:
    """ZSC-Eval's script path-finder occasionally raises (utils.random_move: path > 10 on random3).
    On such a step we take a random move instead of crashing; failures are counted."""

    failures = 0

    def __init__(self, inner):
        self.inner = inner

    def reset(self, mdp, state, player_idx):
        self.inner.reset(mdp, state, player_idx)

    def step(self, mdp, state, player_idx):
        try:
            return self.inner.step(mdp, state, player_idx)
        except (RuntimeError, TypeError, IndexError, ValueError):
            SafeAgent.failures += 1
            return random.choice(Action.ALL_ACTIONS)


SCRIPTED["place_onion_in_pot"] = sa.SCRIPT_AGENTS["place_onion_in_pot"]
SCRIPTED["deliver_soup"] = sa.SCRIPT_AGENTS["deliver_soup"]
# S4 on hard roles (added after the soft-p switch turned out to barely change behavior)
SCRIPTED["role_switch_onion2deliver"] = lambda: SwitchAgent(sa.SCRIPT_AGENTS["place_onion_in_pot"](),
                                                            sa.SCRIPT_AGENTS["deliver_soup"]())
SCRIPTED["role_switch_deliver2onion"] = lambda: SwitchAgent(sa.SCRIPT_AGENTS["deliver_soup"](),
                                                            sa.SCRIPT_AGENTS["place_onion_in_pot"]())


# --------------------------------------------------------------------------
# S2 v2 (human-calibrated) partners and Step-3 probe egos
# --------------------------------------------------------------------------
class FluidRoleAgent:
    """Hard role (onion->pot only, or dish->soup->serve only) that may switch at every 50-step window
    boundary with prob q. q=0.45 matches the human between-window role-switch rate (Carroll 2019, 38-49%)."""

    def __init__(self, q, window=50):
        self.q, self.window = q, window

    def _make(self, role):
        name = "place_onion_in_pot" if role == 0 else "deliver_soup"
        return sa.SCRIPT_AGENTS_BASE[name]()

    def reset(self, mdp, state, player_idx):
        self.t = 0
        self.role = random.randint(0, 1)
        self.cur = self._make(self.role)
        self.cur.reset(mdp, state, player_idx)

    def step(self, mdp, state, player_idx):
        self.t += 1
        if self.t > 1 and (self.t - 1) % self.window == 0 and random.random() < self.q:
            self.role = 1 - self.role
            self.cur = self._make(self.role)
            self.cur.reset(mdp, state, player_idx)
        return self.cur.step(mdp, state, player_idx)


class ComplementAgent(sa.Noisy_Agent):
    """Probe ego WITH the S2 capability: same sub-task scripts and pot-state rules as the balanced bot
    (Noisy_Agent 0.5/0.5), but each new sub-task is chosen to complement the partner:
    partner holds onion -> fetch dish/serve; partner holds dish or soup -> onions; partner empty-handed ->
    serve if a soup is cooking/ready, else onions."""

    def __init__(self):
        super().__init__(onion_ratio=0.5, soup_ratio=0.5, noise_ratio=0.0)
        self._ctx = None

    def make_new_period(self, i=None):
        if i is None and self._ctx is not None:
            mdp, state, idx = self._ctx
            other = state.players[1 - idx]
            held = other.get_object().name if other.has_object() else None
            if held == "onion":
                i = 2
            elif held in ("dish", "soup"):
                i = 0
            else:
                from zsceval.envs.overcooked.script_agent import utils as su
                i = 2 if su.exists(mdp, state, idx, terrain_type="P", obj=["soup", "cooking_soup"]) else 0
        return super().make_new_period(i)

    def reset(self, mdp, state, player_idx):
        self._ctx = (mdp, state, player_idx)
        super().reset(mdp, state, player_idx)

    def step(self, mdp, state, player_idx):
        self._ctx = (mdp, state, player_idx)
        return super().step(mdp, state, player_idx)


sa.SCRIPT_AGENTS_BASE = dict(sa.SCRIPT_AGENTS)  # unwrapped originals, used inside FluidRoleAgent
SCRIPTED["fluid_q0.45"] = lambda: FluidRoleAgent(0.45)
SCRIPTED["fluid_q0.1"] = lambda: FluidRoleAgent(0.1)
SCRIPTED["probe_adapt"] = lambda: ComplementAgent()
SCRIPTED["probe_random"] = lambda: noisy(0.5)
SCRIPTED["probe_fixed_onion"] = sa.SCRIPT_AGENTS["place_onion_in_pot"]
SCRIPTED["probe_adapt_eps0.2"] = lambda: EpsilonAgent(ComplementAgent(), 0.2)
SCRIPTED["probe_random_eps0.2"] = lambda: EpsilonAgent(noisy(0.5), 0.2)
SCRIPTED["probe_fixed_onion_eps0.2"] = lambda: EpsilonAgent(sa.SCRIPT_AGENTS_BASE["place_onion_in_pot"](), 0.2)

for _k, _f in list(SCRIPTED.items()):
    sa.SCRIPT_AGENTS[_k] = (lambda f: (lambda: SafeAgent(f())))(_f)  # the env looks scripted agents up here


# --------------------------------------------------------------------------
# env + policies
# --------------------------------------------------------------------------
def make_args(layout, agent0="", agent1=""):
    parser = get_overcooked_args(get_config())
    parser.add_argument("--use_phi", default=False, action="store_true")
    parser.add_argument("--agent0_policy_name", default="", type=str)
    parser.add_argument("--agent1_policy_name", default="", type=str)
    args = parser.parse_args(
        [
            "--env_name", "Overcooked", "--algorithm_name", "population",
            "--layout_name", layout, "--num_agents", "2", "--episode_length", str(EPISODE_LENGTH),
            "--use_proper_time_limits", "--eval_stochastic", "--overcooked_version", "old",
        ]
    )
    args.agent0_policy_name, args.agent1_policy_name = agent0, agent1
    return args


@functools.lru_cache(maxsize=None)
def _motion_features(layout, counter_goals):
    # The old environment only uses mlp.mp for its BC feature distances.
    # Construct the same single-player planner locally, without opening a planner cache.
    mdp = OvercookedGridworld.from_layout_name(layout)
    return SimpleNamespace(mp=MotionPlanner(mdp, counter_goals=list(counter_goals)))


def _rollout_planner(mdp, mlp_params, **kwargs):
    return _motion_features(mdp.layout_name, tuple(mlp_params["counter_goals"]))


def make_env(layout, agent0="", agent1="", seed=0):
    planner = SimpleNamespace(from_pickle_or_compute=_rollout_planner)
    with patch("zsceval.envs.overcooked.Overcooked_Env.MediumLevelPlanner", planner):
        env = Overcooked(make_args(layout, agent0, agent1), run_dir=None, evaluation=True)
    env.seed(seed)
    return env


class _FrozenActorPolicy:
    def __init__(self, actor):
        self.actor = actor

    @torch.inference_mode()
    def act(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        actions, _, states = self.actor(obs, rnn_states, masks, available_actions, deterministic)
        return actions, states

    def prep_rollout(self):
        self.actor.eval()


@functools.lru_cache(maxsize=None)
def _actor_spaces(layout):
    mdp = OvercookedGridworld.from_layout_name(layout)
    obs = mdp.lossless_state_encoding(mdp.get_standard_start_state())[0]
    return Box(low=0, high=np.inf, shape=obs.shape, dtype=np.float32), Discrete(len(Action.ALL_ACTIONS))


@functools.lru_cache(maxsize=None)
def _frozen_actor(config_path, actor_path):
    # Reconstruct the public store_config.sh architecture. The .pkl path in the
    # benchmark YAML identifies its variant and is never opened.
    layout = config_path.split("/")[0]
    variant = os.path.basename(config_path)
    recurrent = {"mlp_policy_config.pkl": False, "rnn_policy_config.pkl": True}[variant]
    args = make_args(layout)
    args.algorithm_name = "rmappo" if recurrent else "mappo"
    args.use_recurrent_policy = recurrent
    args.cnn_layers_params = "32,3,1,1 64,3,1,1 32,3,1,1"
    obs_space, act_space = _actor_spaces(layout)
    with torch.random.fork_rng(devices=[]):
        actor = R_Actor(args, obs_space, act_space)
    state = torch.load(os.path.join(POOL, actor_path), map_location="cpu", weights_only=True)
    actor.load_state_dict(state, strict=True)
    actor.eval().requires_grad_(False)
    return args, _FrozenActorPolicy(actor)


def load_policy(config_path, actor_path):
    # EvalPolicy holds per-episode recurrent states. Only frozen modules are shared.
    return EvalPolicy(*_frozen_actor(config_path, actor_path))


# --------------------------------------------------------------------------
# rollout
# --------------------------------------------------------------------------
ONION_SIDE = ("pickup_onion_from_O", "PLACEMENT_IN_POT")
DISH_SIDE = ("pickup_dish_from_D", "SOUP_PICKUP", "delivery")
TRACE_WIN = 50


class BiasSwitchPolicy:
    """S2 (Phase C) non-stationary partner: holds several frozen NN policies (e.g. HSP bias agents with
    different reward preferences) and, at every step, switches to another one with probability `hazard`
    (memoryless / exponential spells). Same interface as EvalPolicy, so run_pair treats it as one net.
    `active_log` records (t, member index) at the episode start and at every switch."""

    def __init__(self, members, hazard, names=None):
        self.members, self.hazard = members, hazard
        self.names = names or [str(i) for i in range(len(members))]

    def reset(self, *a):
        for m in self.members:
            m.reset(*a)
        self.t = 0
        self.cur = random.randrange(len(self.members))
        self.active_log = [(0, self.cur)]

    def register_control_agent(self, *a):
        for m in self.members:
            m.register_control_agent(*a)

    def step(self, *a, **k):
        self.t += 1
        if self.t > 1 and len(self.members) > 1 and random.random() < self.hazard:
            self.cur = random.choice([i for i in range(len(self.members)) if i != self.cur])
            self.active_log.append((self.t, self.cur))
        return self.members[self.cur].step(*a, **k)



def event_side(shaped):
    """Most recent task side, from events of one completed step."""
    if any(shaped[name] for name in DISH_SIDE):
        return "dish"
    if any(shaped[name] for name in ONION_SIDE):
        return "onion"
    return None


class RoleSwitchPolicy(BiasSwitchPolicy):
    """Switch between R members using realized task events and current observations."""

    def __init__(self, members, names, settings, candidates=None):
        super().__init__(members, settings["unknown_hazard"], names)
        self.settings = settings
        self.candidates = candidates
        self.other_members = [[j for j in range(len(members)) if j != i]
                              for i in range(len(members))]

    def reset(self, *args):
        super().reset(*args)
        self.own_side = None
        self.target = None
        self.cue = ""
        self.last_change = 0
        self.trigger_log = []

    def observe(self, env, partner_pos, last_info):
        # The next action may use the current state and previous transitions only.
        if last_info is not None:
            shaped = last_info["shaped_info_by_agent"][partner_pos]
            self.own_side = event_side(shaped) or self.own_side
        if self.candidates is None or "gain" not in self.settings:
            return
        state = env.base_env.state
        ego = state.players[1 - partner_pos]
        held = ego.get_object().name if ego.has_object() else None
        self.target, self.cue = None, ""
        if held in ("dish", "soup"):
            self.target, self.cue = "onion", "ego_holds_" + held
        elif held == "onion":
            pots = env.base_env.mdp.get_pot_states(state)["onion"]
            if pots["ready"] or pots["cooking"]:
                self.target, self.cue = "dish", "ego_onion_soup_available"

    def step(self, *args, **kwargs):
        self.t += 1
        hazard = self.settings.get(self.own_side, self.hazard)
        choices = self.other_members[self.cur]
        reason = "hazard"
        if ("gain" in self.settings and self.target is not None and
                self.own_side != self.target and self.t - self.last_change >= 8):
            # A matching R member can finish its current subtask before a second
            # role event is visible. Do not replace it on every step of the same cue.
            if self.cur not in self.candidates[self.target]:
                hazard = hazard + (1 - hazard) * self.settings["gain"]
                choices = self.candidates[self.target]
                reason = self.cue
        if self.t > 1 and choices and random.random() < hazard:
            if (self.own_side and "opposite_probability" in self.settings and
                    random.random() < self.settings["opposite_probability"]):
                target = "dish" if self.own_side == "onion" else "onion"
                choices = [i for i in self.candidates[target] if i != self.cur]
                reason = "opposite_own_role"
            self.cur = random.choice(choices)
            self.active_log.append((self.t, self.cur))
            self.trigger_log.append((self.t, self.names[self.cur], self.own_side, reason))
            self.last_change = self.t
        return self.members[self.cur].step(*args, **kwargs)


def load_partner_net(partner):
    """NN partner spec -> policy. dict(config, actor) or dict(switch=[spec...], hazard=h)."""
    if "bc_layout" in partner:
        from s5_bc import load
        return load(partner["bc_layout"])
    if "switch" in partner:
        members = [load_policy(s["config"], s["actor"]) for s in partner["switch"]]
        if "settings" in partner:
            return RoleSwitchPolicy(members, partner["names"], partner["settings"], partner.get("candidates"))
        return BiasSwitchPolicy(members, partner["hazard"], partner.get("names"))
    return load_policy(partner["config"], partner["actor"])


def run_pair(layout, ego, partner, ego_pos, n_episodes, seed=0, deterministic=False, trace=False, log=False,
             paired_seed=False):
    """ego: dict(config, actor). partner: dict(config, actor), dict(script=name) or
    dict(switch=[specs], hazard=h) (BiasSwitchPolicy).
    ego_pos: player index (0/1) the ego controls. Returns list of per-episode dicts.
    trace=True adds, per agent and per 50-step window w, columns {role}_won{w} / {role}_wdi{w}
    (onion-side / dish-side event counts), used for the role-switch rate.
    log=True adds per-step logs for the human-likeness metrics (human_likeness.py format):
      events  JSON [[t, who, event], ...], who 0 = ego, 1 = partner, t = 1..400, event in ONION_SIDE+DISH_SIDE
      acts_ego / acts_partner  400-char strings, s = stay, i = interact, m = move
      switches JSON [[t, member], ...] for a BiasSwitchPolicy partner"""
    partner_pos = 1 - ego_pos
    names = ["", ""]
    if "script" in partner:
        names[partner_pos] = "script:" + partner["script"]
    if "script" in ego:  # scripted probe ego (Step 3)
        names[ego_pos] = "script:" + ego["script"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = make_env(layout, *names, seed=seed)

    nets = {} if "script" in ego else {ego_pos: load_policy(ego["config"], ego["actor"])}
    if "script" not in partner:
        nets[partner_pos] = load_partner_net(partner)

    if paired_seed:
        # Equalize sampling after model construction, which may initialize scratch tensors.
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    out = []
    for ep in range(n_episodes):
        obs, _, avail = env.reset()
        for pos, pol in nets.items():
            pol.reset(1, 2)
            pol.register_control_agent(0, pos)
        info = None
        nwin = EPISODE_LENGTH // TRACE_WIN
        win = {p: np.zeros((nwin, 2)) for p in (0, 1)}
        evlog, acts_s = [], {0: [], 1: []}
        partner_policy = nets.get(partner_pos)
        for t in range(EPISODE_LENGTH):
            if isinstance(partner_policy, RoleSwitchPolicy):
                partner_policy.observe(env, partner_pos, info)
            acts = [0, 0]
            for pos, pol in nets.items():
                a = pol.step(
                    np.asarray(obs[pos])[None],
                    [(0, pos)],
                    deterministic=deterministic,
                    available_actions=np.asarray(avail[pos])[None],
                )
                acts[pos] = int(np.asarray(a).reshape(-1)[0])
            obs, _, _, done, info, avail = env.step([[acts[0]], [acts[1]]])
            if trace:
                for p in (0, 1):
                    si = info["shaped_info_by_agent"][p]
                    win[p][min(t // TRACE_WIN, nwin - 1)] += (sum(si[k] for k in ONION_SIDE),
                                                             sum(si[k] for k in DISH_SIDE))
            if log:
                for p in (0, 1):
                    si = info["shaped_info_by_agent"][p]
                    who = 0 if p == ego_pos else 1
                    for k in ONION_SIDE + DISH_SIDE:
                        for _ in range(int(si[k])):
                            evlog.append((t + 1, who, k))
                    acts_s[who].append("s" if si["STAY"] else ("m" if si["MOVEMENT"] else "i"))
            if done[0]:
                break
        epi = info["episode"]
        row = {"episode": ep, "reward": float(epi["ep_sparse_r"])}
        cat = epi["ep_category_r_by_agent"]
        for role, pos in (("ego", ego_pos), ("partner", partner_pos)):
            for i, k in enumerate(SHAPED_INFOS):
                row[f"{role}_{k}"] = float(cat[pos][i])
            if trace:
                for w in range(nwin):
                    row[f"{role}_won{w}"], row[f"{role}_wdi{w}"] = map(float, win[pos][w])
        if log:
            import json
            row["events"] = json.dumps(evlog)
            row["acts_ego"], row["acts_partner"] = "".join(acts_s[0]), "".join(acts_s[1])
            pol = nets.get(partner_pos)
            row["switches"] = json.dumps(getattr(pol, "active_log", []))
            if isinstance(pol, RoleSwitchPolicy):
                row["trigger_log"] = json.dumps(pol.trigger_log)
        out.append(row)
    return out


if __name__ == "__main__":
    # smoke test: FCP s36 seed1 vs one bias partner and one bot
    ego = dict(config="random1/policy_config/rnn_policy_config.pkl", actor="random1/fcp/s2/fcp-S2-s36/1.pt")
    bias = dict(config="random1/policy_config/mlp_policy_config.pkl", actor="random1/hsp/s1/hsp/hsp3_final_w0_actor.pt")
    import time
    t = time.time()
    print(run_pair("random1", ego, bias, 0, 2))
    print(run_pair("random1", ego, dict(script="bot_p0.5"), 1, 1))
    print("sec", time.time() - t, file=sys.stderr)
