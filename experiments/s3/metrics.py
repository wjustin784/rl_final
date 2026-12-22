"""S3 partner-side metrics on a StepLog (S3_METRICS.md section 3 and 0.3-0.5).

Every step of every player gets: effective or idle, the kind of idle, and a side label.
Steps are then grouped into subtasks, and each subtask gets T (steps), M (effective steps),
the idle counts and, for standard subtasks, L (shortest path).

    L/T = (L/M) * e * m
    e = 1 - (W_pot + W_coll) / T                 held up by the pot or by the teammate
    m = 1 - W_other / (T - W_pot - W_coll)       the speed term
"""
import functools
from collections import deque

import numpy as np

from s3.steplog import DIRS, DISH, EV, INTERACT, ONION, STAY

COOK_TIME, SOUP_ITEMS = 20, 3
SEG = 400            # steps per segment, same as S2 (human_roles.SEG)
PAUSE = 5            # a pause = at least this many STAY in a row
REPRESS_WIN = 3      # a no-effect INTERACT within this many steps of an effective one on the same tile

# idle classes of a step; 0 = effective
EFF, W_POT, W_COLL, W_STAY, W_WALL, W_INT = range(6)
IDLE_OTHER = (W_STAY, W_WALL, W_INT)

PICKUPS = {EV["pickup_onion_from_O"]: "O", EV["pickup_onion_from_X"]: "O",
           EV["pickup_dish_from_D"]: "D", EV["pickup_dish_from_X"]: "D", EV["pickup_soup_from_X"]: "D"}
EMPTYING = {EV[k] for k in ("PLACEMENT_IN_POT", "delivery", "put_onion_on_X", "put_dish_on_X", "put_soup_on_X")}
STANDARD = {(EV["pickup_onion_from_O"], EV["PLACEMENT_IN_POT"]): "O",
            (EV["pickup_dish_from_D"], EV["SOUP_PICKUP"], EV["delivery"]): "D"}


# ------------------------------------------------------------------ map
class Layout:
    """Terrain of one map and all shortest paths over (cell, facing)."""

    def __init__(self, name, mdp=None):
        from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
        mdp = mdp or OvercookedGridworld.from_layout_name(name)
        assert mdp.soup_cooking_time == COOK_TIME and mdp.num_items_for_soup == SOUP_ITEMS
        self.name = name
        self.grid = [list(row) for row in mdp.terrain_mtx]
        self.pots = list(mdp.get_pot_locations())
        self.floor = {(x, y) for y, r in enumerate(self.grid) for x, c in enumerate(r) if c == " "}
        self._dist = {}

    def step(self, node, d):
        """Press direction d: walk if the next cell is floor, otherwise only turn."""
        (x, y), _ = node
        nxt = (x + DIRS[d][0], y + DIRS[d][1])
        return (nxt if nxt in self.floor else (x, y), d)

    def dist_from(self, node):
        if node not in self._dist:
            seen, q = {node: 0}, deque([node])
            while q:
                u = q.popleft()
                for d in range(4):
                    v = self.step(u, d)
                    if v not in seen:
                        seen[v] = seen[u] + 1
                        q.append(v)
            self._dist[node] = seen
        return self._dist[node]

    def dist(self, a, b):
        return self.dist_from(a)[b]

    def facing(self, pos, ori):
        return (int(pos[0]) + DIRS[ori][0], int(pos[1]) + DIRS[ori][1])


@functools.lru_cache(maxsize=None)
def get_layout(name):
    return Layout(name)


# ------------------------------------------------------------------ steps
def label_steps(log, i, lay=None):
    """Arrays over steps for player i.

    cls      0 effective, else the idle class (first match: pot, teammate, other)
    blocked  tried to walk onto floor but stayed put, so the teammate was in the way
    side     'O', 'D' or 'U' (S3_METRICS.md 0.3)
    """
    lay = lay or get_layout(log.layout)
    T, j = log.T, 1 - i
    act, ev = log.act[:, i], log.ev[:, i]
    cls, blocked = np.zeros(T, dtype=np.int8), np.zeros(T, dtype=bool)
    last_blocked = False  # was the latest non-STAY action a blocked move?
    for t in range(T):
        a, pos = int(act[t]), log.pos[t, i]
        same_pos = pos[0] == log.pos[t + 1, i, 0] and pos[1] == log.pos[t + 1, i, 1]
        if a < 4:
            target = (int(pos[0]) + DIRS[a][0], int(pos[1]) + DIRS[a][1])
            blocked[t] = same_pos and target in lay.floor
            idle = same_pos and log.ori[t, i] == log.ori[t + 1, i]
        else:
            idle = a == STAY or ev[t] == 0
        if idle:
            f = lay.facing(pos, log.ori[t, i])
            if f in lay.pots and _cooking(log.pot[t, lay.pots.index(f)]):
                cls[t] = W_POT
            elif blocked[t] or last_blocked or f == tuple(log.pos[t, j]):
                cls[t] = W_COLL
            else:
                cls[t] = W_STAY if a == STAY else (W_WALL if a < 4 else W_INT)
        if a != STAY:
            last_blocked = bool(blocked[t])
    return dict(cls=cls, blocked=blocked, side=side_labels(log, i))


def _cooking(pot):
    return pot[0] == SOUP_ITEMS and pot[1] < COOK_TIME


def side_labels(log, i):
    side, nxt = np.full(log.T, "U"), "U"
    for t in range(log.T - 1, -1, -1):
        nxt = PICKUPS.get(int(log.ev[t, i]), nxt)
        h = log.held[t, i]
        side[t] = nxt if h == 0 else ("O" if h == ONION else "D")
    return side


# ------------------------------------------------------------------ subtasks
def n_segments(T):
    return T // SEG + (T % SEG >= SEG // 2)


def subtasks(log, i, lab=None, lay=None):
    """List of dicts, one per subtask of player i (S3_METRICS.md 0.4).

    A subtask ends on the step where the hand goes from full to empty, and starts right after the
    previous end. `num` counts standard subtasks per side from 1, in completion order; 0 = not standard.
    `kept` is False when the subtask ends after the last counted segment.
    """
    lay = lay or get_layout(log.layout)
    lab = lab or label_steps(log, i, lay)
    nseg, count, out, t0 = n_segments(log.T), {"O": 0, "D": 0}, [], 0
    for t1 in np.nonzero(np.isin(log.ev[:, i], list(EMPTYING)))[0]:
        t1 = int(t1)
        hits = [t for t in range(t0, t1 + 1) if log.ev[t, i]]
        std = STANDARD.get(tuple(int(log.ev[t, i]) for t in hits))
        c = np.bincount(lab["cls"][t0:t1 + 1], minlength=6)
        r = dict(t0=t0, t1=t1, side=str(lab["side"][t1]), std=std is not None, num=0, seg=t1 // SEG,
                 kept=t1 // SEG < nseg, T=t1 + 1 - t0, M=int(c[EFF]), W_pot=int(c[W_POT]), W_coll=int(c[W_COLL]),
                 W_stay=int(c[W_STAY]), W_wall=int(c[W_WALL]), W_int=int(c[W_INT]), L=np.nan)
        if std:
            count[std] += 1
            r["num"] = count[std]
            r["L"] = shortest(log, i, t0, hits, lay)
        out.append(r)
        t0 = t1 + 1
    return out


def shortest(log, i, t0, hits, lay):
    """Shortest path through the spots where the player actually interacted, plus the interactions."""
    nodes = [(tuple(int(v) for v in log.pos[t, i]), int(log.ori[t, i])) for t in [t0] + hits]
    return sum(lay.dist(a, b) for a, b in zip(nodes, nodes[1:])) + len(hits)


def terms(L, M, T, W_pot, W_coll, W_other):
    """The speed decomposition from summed counts."""
    e = 1 - (W_pot + W_coll) / T
    m = 1 - W_other / (T - W_pot - W_coll)
    return dict(LT=L / T, LM=L / M, e=e, m=m)


# ------------------------------------------------------------------ other partner-side metrics
def pauses(log, i):
    """[(length, last step)] of runs of at least PAUSE STAY actions."""
    out, run = [], 0
    for t in range(log.T + 1):
        if t < log.T and log.act[t, i] == STAY:
            run += 1
        else:
            if run >= PAUSE:
                out.append((run, t - 1))
            run = 0
    return out


def invalid_interacts(log, i, lay=None):
    """Counts for #7: all INTERACTs, and the no-effect ones split into repress / early / other."""
    lay = lay or get_layout(log.layout)
    r, last = dict(n_int=0, repress=0, early=0, other=0), {}
    for t in np.nonzero(log.act[:, i] == INTERACT)[0]:
        f = lay.facing(log.pos[t, i], log.ori[t, i])
        r["n_int"] += 1
        if log.ev[t, i]:
            last[f] = t
        elif f in last and t - last[f] <= REPRESS_WIN:
            r["repress"] += 1
        elif log.held[t, i] == DISH and f in lay.pots and _cooking(log.pot[t, lay.pots.index(f)]):
            r["early"] += 1
        else:
            r["other"] += 1
    return r


def detours(log, i, lab):
    """#8: after a blocked move, a move in another direction within 3 steps."""
    b = np.nonzero(lab["blocked"])[0]
    n = 0
    for t in b:
        nxt = [a for a in log.act[t + 1:t + 4, i] if a < 4]
        n += any(a != log.act[t, i] for a in nxt)
    return dict(blocked=len(b), detour=int(n))


def handovers(log, lay=None):
    """#18: for each item, how often player A puts it on a counter and B takes it from the same cell."""
    lay = lay or get_layout(log.layout)
    put = {EV["put_onion_on_X"]: "onion", EV["put_dish_on_X"]: "dish", EV["put_soup_on_X"]: "soup"}
    take = {EV["pickup_onion_from_X"], EV["pickup_dish_from_X"], EV["pickup_soup_from_X"]}
    owner, out = {}, [dict(onion=0, dish=0, soup=0) for _ in (0, 1)]
    for t in range(log.T):
        for i in (0, 1):  # same order as the MDP resolves interacts
            e = int(log.ev[t, i])
            if e in put:
                owner[lay.facing(log.pos[t, i], log.ori[t, i])] = (i, put[e])
            elif e in take:
                who = owner.pop(lay.facing(log.pos[t, i], log.ori[t, i]), None)
                if who and who[0] != i:
                    out[who[0]][who[1]] += 1
    return out


def pot_preference(log, i, lay=None):
    """#14: |u1 - u2|, the share of placements and soup pickups at each pot. Two-pot maps only."""
    lay = lay or get_layout(log.layout)
    if len(lay.pots) != 2:
        return np.nan
    n = [0, 0]
    for t in np.nonzero(np.isin(log.ev[:, i], [EV["PLACEMENT_IN_POT"], EV["SOUP_PICKUP"]]))[0]:
        n[lay.pots.index(lay.facing(log.pos[t, i], log.ori[t, i]))] += 1
    return abs(n[0] - n[1]) / sum(n) if sum(n) else np.nan


# ------------------------------------------------------------------ ego-side counts
def side_counts(log, i, side=None):
    """Per game: steps and subtasks on each side (S3_METRICS.md M3). All subtasks, standard or not."""
    side = side_labels(log, i) if side is None else side
    ends = np.isin(log.ev[:, i], list(EMPTYING))
    return {**{f"T_{x}": int((side == x).sum()) for x in "ODU"},
            **{f"N_{x}": int((side[ends] == x).sum()) for x in "OD"}}
