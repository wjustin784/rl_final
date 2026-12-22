"""S3 per-step log: one format for human replays and agent rollouts (S3_METRICS.md 0.1).

Everything in s3/metrics.py reads this format, so humans and agents go through the same code.
State arrays (pos, ori, held, pot) hold the state BEFORE step t, plus one last row for the state after
the final action: state t and state t + 1 are the two sides of action t.
"""
import numpy as np

from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action, Direction

DIRS = list(Direction.INDEX_TO_DIRECTION)  # N, S, E, W -> 0..3, same numbers as the move actions
ACTIONS = list(Action.INDEX_TO_ACTION)     # N, S, E, W, STAY, INTERACT -> 0..5
STAY, INTERACT = ACTIONS.index(Action.STAY), ACTIONS.index(Action.INTERACT)
HELD = {None: 0, "onion": 1, "dish": 2, "soup": 3}
ONION, DISH, SOUP = 1, 2, 3

# The 11 counters that mean an INTERACT changed something. An INTERACT with none of them had no effect
# (S3_METRICS.md 3.5). 0 in the `ev` array means "no effect".
EFFECTS = ("put_onion_on_X", "put_dish_on_X", "put_soup_on_X",
           "pickup_onion_from_X", "pickup_onion_from_O",
           "pickup_dish_from_X", "pickup_dish_from_D", "pickup_soup_from_X",
           "SOUP_PICKUP", "PLACEMENT_IN_POT", "delivery")
EV = {name: k for k, name in enumerate(EFFECTS, 1)}


class StepLog:
    """One game (two players). T = number of steps."""

    def __init__(self, layout, pos, ori, held, pot, act, ev, acted):
        self.layout = layout
        self.pos = pos      # (T+1, 2, 2) x, y
        self.ori = ori      # (T+1, 2)    0..3
        self.held = held    # (T+1, 2)    0 nothing, 1 onion, 2 dish, 3 soup
        self.pot = pot      # (T+1, n_pots, 2) number of onions, cooking time
        self.act = act      # (T, 2)      0..5
        self.ev = ev        # (T, 2)      0 = no effect event, else EV[name]
        self.acted = acted  # (T, 2)      False = STAY inserted by the slow-partner wrapper
        self.T = len(act)


class Recorder:
    """Feed it state, step, state, step, ..., state."""

    def __init__(self, layout, mdp):
        self.layout = layout
        self.pots = list(mdp.get_pot_locations())
        self.s, self.a = [], []

    def state(self, st):
        self.s.append((
            [p.position for p in st.players],
            [DIRS.index(p.orientation) for p in st.players],
            [HELD[p.held_object.name if p.held_object is not None else None] for p in st.players],
            [tuple(st.objects[k].state[1:]) if k in st.objects else (0, 0) for k in self.pots],
        ))

    def step(self, joint_action, shaped_info, acted=(True, True)):
        ev = [0, 0]
        for i in (0, 1):
            if joint_action[i] == Action.INTERACT:
                hit = [EV[k] for k in EFFECTS if shaped_info[i][k]]
                assert len(hit) <= 1, hit
                ev[i] = hit[0] if hit else 0
        self.a.append(([ACTIONS.index(a) for a in joint_action], ev, list(acted)))

    def finish(self):
        assert len(self.s) == len(self.a) + 1, (len(self.s), len(self.a))
        pos, ori, held, pot = zip(*self.s)
        act, ev, acted = zip(*self.a)
        return StepLog(self.layout, np.array(pos, dtype=np.int16), np.array(ori, dtype=np.int8),
                       np.array(held, dtype=np.int8), np.array(pot, dtype=np.int16),
                       np.array(act, dtype=np.int8), np.array(ev, dtype=np.int8), np.array(acted, dtype=bool))
