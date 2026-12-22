"""Replay the Carroll et al. 2019 human-human games inside ZSC-Eval's old Overcooked MDP.

Human games and agent games then share the same event counters (S3_IMPLEMENTATION 3.1).
`python -m s3.replay` (from experiments/) checks the replay against the recorded data.
"""
import ast
import json

import pandas as pd

from human_roles import HH, human_events
from s3.steplog import EV, HELD, Recorder
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, PlayerState

MAP = {"coordination_ring": "random1", "random3": "random3", "asymmetric_advantages": "unident_s"}


def to_act(a):
    return Action.INTERACT if a == "INTERACT" else tuple(a)


def load_hh(layouts=None):
    """All human-human rows (all five 2019 maps unless `layouts` is given)."""
    hh = pd.read_csv(HH)
    hh = hh[hh.player_0_is_human & hh.player_1_is_human]
    return hh if layouts is None else hh[hh.layout_name.isin(layouts)]


def games(hh):
    """Yield (layout_name, trial_id, rows in play order)."""
    for (lname, trial), d in hh.groupby(["layout_name", "trial_id"]):
        yield lname, int(trial), d.sort_values("cur_gameloop")


def replay(d, zsc_layout, mdp=None):
    """Row k holds the state before the k-th joint action."""
    mdp = mdp or OvercookedGridworld.from_layout_name(zsc_layout)
    first = json.loads(d.state.iloc[0])
    st = mdp.get_standard_start_state()
    st.players = tuple(PlayerState(tuple(p["position"]), tuple(p["orientation"])) for p in first["players"])
    rec, reward = Recorder(zsc_layout, mdp), 0
    rec.state(st)
    for ja in d.joint_action:
        joint = tuple(to_act(a) for a in ast.literal_eval(ja))
        st, info = mdp.get_state_transition(st, joint)
        rec.step(joint, info["shaped_info_by_agent"])
        rec.state(st)
        reward += sum(info["sparse_reward_by_agent"])
    log = rec.finish()
    log.reward = reward
    return log


def load_games(layouts=tuple(MAP)):
    """[(meta, StepLog)] for the human-human games on our three maps."""
    out, mdps = [], {}
    for lname, trial, d in games(load_hh(layouts)):
        z = MAP[lname]
        if z not in mdps:
            mdps[z] = OvercookedGridworld.from_layout_name(z)
        meta = dict(layout=z, lname=lname, trial=trial, pid=(int(d.player_0_id.iloc[0]), int(d.player_1_id.iloc[0])))
        out.append((meta, replay(d, z, mdps[z])))
    return out


def verify_replay():
    names = ["SOUP_PICKUP", "pickup_dish_from_D", "delivery", "pickup_onion_from_O", "PLACEMENT_IN_POT"]
    n_games, bad = 0, []
    tot = {k: [0, 0, 0] for k in names}  # player-games equal, S2 inference total, replay total
    for lname, trial, d in games(load_hh(MAP)):
        log = replay(d, MAP[lname])
        n_games += 1
        states = [json.loads(s) for s in d.state]
        # position, orientation and held object of both players, before every step
        for t, s in enumerate(states):
            for i, p in enumerate(s["players"]):
                h = HELD[p["held_object"]["name"] if p.get("held_object") else None]
                if tuple(p["position"]) != tuple(log.pos[t, i]):
                    bad.append((lname, trial, t, i, "position"))
                if h != log.held[t, i]:
                    bad.append((lname, trial, t, i, "held"))
        if log.reward / 20 != d.score.max() / 5:  # 5 points per soup in the 2019 data, 20 in ZSC-Eval
            bad.append((lname, trial, "soups", log.reward / 20, d.score.max() / 5))
        grid = [r.replace("1", " ").replace("2", " ") for r in ast.literal_eval(d["layout"].iloc[0])]
        evs = human_events(d, grid)
        for k in names:
            for i in (0, 1):
                s2, ours = sum(e == k and j == i for _, j, e in evs), int((log.ev[:, i] == EV[k]).sum())
                tot[k][0] += s2 == ours; tot[k][1] += s2; tot[k][2] += ours
    print(f"{n_games} games; mismatches in position / held object / soups: {len(bad)}")
    for b in bad[:10]:
        print("  ", b)
    print(pd.DataFrame(tot, index=["player-games equal (of 110)", "S2 inference", "replay"]).T.to_string())
    return bad


if __name__ == "__main__":
    verify_replay()
