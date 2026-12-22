"""Overcooked routes with orientation and a final interaction cost."""
from collections import deque
from functools import lru_cache

from ..metrics import INTERACT, STAY, cooking, held, object_map, offset, terrain

DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
STAGES = {"onion": "prep", "soup": "serve", "dish": "plate"}
OUTCOMES = {"prep": "PLACEMENT_IN_POT", "serve": "delivery", "plate": "SOUP_PICKUP"}


def oriented(player):
    return tuple(player["position"]), tuple(player["orientation"])


@lru_cache(maxsize=64)
def stations(grid, tile):
    return tuple((x, y) for y, row in enumerate(grid) for x, value in enumerate(row) if value == tile)


@lru_cache(maxsize=32768)
def _route(grid, start, destinations, blocked):
    if not destinations:
        return None, None
    queue = deque([(start, 1, None)])
    seen = {start}
    while queue:
        (pos, orientation), cost, first = queue.popleft()
        if offset(pos, orientation) in destinations:
            return cost, first or INTERACT
        for direction in DIRECTIONS:
            nxt = offset(pos, direction)
            if nxt == blocked:
                continue
            if terrain(grid, nxt) != " ":
                nxt = pos
            key = (nxt, direction)
            if key not in seen:
                queue.append((key, cost + 1, first or direction))
                seen.add(key)
    return None, None


def route(grid, player, destinations, blocked=None):
    return _route(grid, oriented(player), tuple(sorted(destinations)), blocked)


def pot_count(obj):
    if not obj:
        return 0
    return len(obj["_ingredients"]) if "_ingredients" in obj else obj["state"][1]


def ready(obj, cook_time):
    return pot_count(obj) == 3 and not cooking(obj, cook_time) if obj else False


def goals(grid, objects, stage, cook_time):
    if stage == "serve":
        return stations(grid, "S")
    pots = stations(grid, "P")
    if stage == "prep":
        return tuple(p for p in pots if pot_count(objects.get(p)) < 3)
    if stage == "plate":
        return tuple(p for p in pots if ready(objects.get(p), cook_time))
    return ()


def eta_to_task(grid, state, seat, stage, dest=None, cook_time=20, objects=None):
    """Lower bound for direct completion, including a dispenser visit if needed.

    Routes disregard the other player's location and can use any access side.
    Held incompatible cargo is outside this direct-path bound.
    """
    player = state["players"][seat]
    item = held(player)
    if objects is None:
        objects = object_map(state)
    destinations = goals(grid, objects, stage, cook_time)
    if dest is not None:
        destinations = (dest,) if dest in destinations else ()
    cost, _ = route(grid, player, destinations)
    if item in STAGES and STAGES[item] == stage:
        return cost
    dispenser = {"prep": "O", "plate": "D"}.get(stage) if item is None else None
    if dispenser is None or not destinations:
        return None
    options = []
    for source in stations(grid, dispenser):
        for dx, dy in DIRECTIONS:
            pos = (source[0] - dx, source[1] - dy)
            if terrain(grid, pos) != " ":
                continue
            to_source = _route_to_pose(grid, oriented(player), (pos, (dx, dy)))
            at_source = {"position": pos, "orientation": (dx, dy)}
            to_task, _ = route(grid, at_source, destinations)
            if to_source is not None and to_task is not None:
                options.append(to_source + 1 + to_task)
    return min(options, default=None)


@lru_cache(maxsize=16384)
def _route_to_pose(grid, start, end):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (pos, orientation), cost = queue.popleft()
        if (pos, orientation) == end:
            return cost
        for direction in DIRECTIONS:
            nxt = offset(pos, direction)
            if terrain(grid, nxt) != " ":
                nxt = pos
            key = (nxt, direction)
            if key not in seen:
                seen.add(key)
                queue.append((key, cost + 1))
    return None


def navigation(grid, player, destinations, other):
    cost, act = route(grid, player, destinations, tuple(other["position"]))
    if cost is None:
        _, act = route(grid, player, destinations)
    return act or STAY
