"""Capability manipulations and shared execution policies for controlled S3 probes."""
import random
from functools import lru_cache

from ..metrics import INTERACT, STAY, held, object_map, offset, target, terrain
from .routes import DIRECTIONS, eta_to_task, goals, navigation, route, stations


@lru_cache(maxsize=8)
def circulation(grid):
    floor = set(stations(grid, " "))
    first = min(floor, key=lambda p: (p[1], p[0]))
    adjacent = {p: [d for d in ((1, 0), (0, 1), (-1, 0), (0, -1)) if offset(p, d) in floor] for p in floor}
    if any(len(v) != 2 for v in adjacent.values()):
        raise ValueError("The shared one-way movement control requires a single ring of walkable tiles")
    prev = None
    point = first
    advances = {}
    while point not in advances:
        direction = next(d for d in adjacent[point] if offset(point, d) != prev)
        advances[point] = (direction, prev)
        prev, point = point, offset(point, direction)
    if point != first or set(advances) != floor:
        raise ValueError("The movement control requires a connected ring")
    advances[first] = advances[first][0], prev
    return advances


class KitchenPolicy:
    """Shared motor planner with configurable prep or service priority."""
    def __init__(self, grid, cook_time, role, circulate=False):
        self.grid = grid
        self.cook_time = cook_time
        self.role = role
        self.flow = circulation(grid) if circulate else {}

    def remaining(self, p, destinations):
        if not self.flow:
            return route(self.grid, p, destinations)[0]
        pos, orientation = tuple(p["position"]), tuple(p["orientation"])
        for n in range(len(self.flow)):
            if offset(pos, orientation) in destinations:
                return n + 1
            if any(offset(pos, d) in destinations for d in DIRECTIONS):
                return n + 2
            orientation = self.flow[pos][0]
            pos = offset(pos, orientation)
        return None

    def act(self, p, destinations, other):
        if not self.flow:
            return navigation(self.grid, p, destinations, other) if destinations else STAY
        pos = tuple(p["position"])
        direction, behind = self.flow[pos]
        if not destinations:
            return direction if tuple(other["position"]) == behind else STAY
        if target(p) in destinations:
            return INTERACT
        return next((d for d in DIRECTIONS if offset(pos, d) in destinations), direction)

    def step(self, state, seat, help_prep=False):
        players = state["players"]
        p, other = players[seat], players[1-seat]
        item = held(p)
        objects = object_map(state)
        available = goals(self.grid, objects, "prep", self.cook_time)
        ready = goals(self.grid, objects, "plate", self.cook_time)
        if item == "onion":
            return self.act(p, available, other)
        if item == "soup":
            return self.act(p, stations(self.grid, "S"), other)
        if item == "dish":
            if not ready:
                free_counters = tuple(pos for pos in stations(self.grid, "X") if pos not in objects)
                if self.role == "prep" and available and free_counters:
                    return self.act(p, free_counters, other)
                return self.act(p, (), other)
            return self.act(p, ready, other)
        if self.role == "prep" and available:
            return self.act(p, stations(self.grid, "O"), other)
        if ready and (self.role == "serve" or held(other) not in ("dish", "soup")):
            return self.act(p, stations(self.grid, "D"), other)
        if help_prep and available:
            return self.act(p, stations(self.grid, "O"), other)
        return self.act(p, (), other)


class Delay:
    """Throttle directional actions within a cargo stage or across the whole policy.

    The B recovery mode instead emits invalid repeats on a dispenser while
    carrying cargo, then briefly pauses before the next policy decision executes.
    """
    def __init__(self, model, dose, seed):
        self.model = model
        self.dose = dose
        self.rng = random.Random(seed)
        self.remaining = 0
        self.presses = 0
        self.recovery_used = False

    def step(self, state, seat, grid, intended, cook_time):
        p = state["players"][seat]
        carrying = held(p)
        draw = self.rng.random()
        if self.model == "recovery":
            if carrying != "onion":
                self.recovery_used = False
                self.remaining = self.presses = 0
            if self.remaining:
                self.remaining -= 1
                if self.presses:
                    self.presses -= 1
                    return INTERACT, "repeated_tap"
                return STAY, "recovery_pause"
            eligible = carrying == "onion" and not self.recovery_used and intended not in (STAY, INTERACT)
            if eligible and terrain(grid, target(p)) == "O" and draw < self.dose:
                self.recovery_used = True
                self.remaining = 8
                self.presses = 1
                return INTERACT, "initial_tap"
            return intended, ""
        prep_possible = carrying == "onion" and bool(goals(grid, object_map(state), "prep", cook_time))
        eligible = self.model == "global" or (self.model == "prep" and prep_possible)
        if eligible and intended not in (STAY, INTERACT) and draw < self.dose:
            return STAY, "throttle"
        return intended, ""


class HelpPolicy:
    """Only the cue changes across the shared-motor Ego controls."""
    def __init__(self, mode, grid, cook_time, source_schedule=(), threshold=4, circulate=False):
        self.mode = mode
        self.motor = KitchenPolicy(grid, cook_time, "serve", circulate)
        self.schedule = frozenset(source_schedule)
        self.threshold = threshold
        self.age = 0
        self.initial_eta = None
        self.pending = 0

    def step(self, state, seat, t):
        grid, cook_time = self.motor.grid, self.motor.cook_time
        p, other = state["players"][seat], state["players"][1-seat]
        objects = object_map(state)
        valid = goals(grid, objects, "prep", cook_time)
        if held(other) == "onion" and valid:
            eta = self.motor.remaining(other, valid)
            if self.initial_eta is None:
                self.initial_eta = eta
                self.age = 0
            else:
                self.age += 1
            lagged = eta is not None and self.initial_eta is not None and self.age + eta - self.initial_eta >= self.threshold
        else:
            self.age = 0
            self.initial_eta = None
            lagged = False
        if (self.mode == "contingent" and lagged) or (self.mode == "yoked" and t in self.schedule):
            self.pending = 5
        can_help = (
            held(p) is None and valid and not goals(grid, objects, "plate", cook_time)
            and eta_to_task(grid, state, seat, "prep", cook_time=cook_time, objects=objects) is not None
        )
        help_now = bool(self.pending and can_help)
        self.pending = max(0, self.pending - 1)
        return self.motor.step(state, seat, help_now), "prep_help" if help_now else ""
