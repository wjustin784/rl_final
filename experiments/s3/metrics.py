"""Measurements shared by the 2019 trajectories and S3 rollouts."""
from collections import Counter
from math import nan

from experiments.human_roles import DISH, ONION, held

STAY = (0, 0)
INTERACT = "interact"
ACTIONS = {STAY, INTERACT, (1, 0), (-1, 0), (0, 1), (0, -1)}
PROGRESS = {"PLACEMENT_IN_POT", "SOUP_PICKUP", "delivery"}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else nan


def offset(position, direction):
    return tuple(a + b for a, b in zip(position, direction))


def target(player):
    return offset(player["position"], player["orientation"])


def terrain(grid, position):
    x, y = position
    return grid[y][x] if 0 <= y < len(grid) and 0 <= x < len(grid[y]) else "outside"


def object_map(state):
    return {tuple(obj["position"]): obj for obj in state["objects"]}


def cooking(obj, legacy_cook_time):
    if not obj or obj["name"] != "soup":
        return False
    if "is_cooking" in obj:
        return obj["is_cooking"]
    _, items, tick = obj["state"]
    return items == 3 and tick < legacy_cook_time


def object_contents(obj):
    if obj is None:
        return None
    if obj["name"] != "soup":
        return obj["name"]
    if "state" in obj:
        return obj["name"], tuple(obj["state"][:2])
    return obj["name"], tuple(i["name"] for i in obj["_ingredients"])


def transition(before, after, actions, grid, legacy_cook_time):
    """Classify interactions in the observed transition and record movement controls.

    With simultaneous interactions at the same target, held-item changes
    identify successes. A no-effect attempt is flagged as
    contested so it can be excluded from the suspected-error proxy.
    """
    objects0, objects1 = object_map(before), object_map(after)
    players = before["players"]
    positions = [tuple(p["position"]) for p in players]
    reached = [target(p) for p in players]
    attempted = [
        nxt if a not in (INTERACT, STAY) and terrain(grid, nxt := offset(p, a)) == " " else p
        for a, p in zip(actions, positions)
    ]
    conflict = (attempted[0] == attempted[1] or attempted == positions[::-1]) and attempted != positions
    shared_interact = actions == (INTERACT, INTERACT) and reached[0] == reached[1]
    rows = []
    for i, (player, action, pos) in enumerate(zip(players, actions, reached)):
        tile = terrain(grid, pos)
        item = held(player)
        pot_cooking = tile == "P" and cooking(objects0.get(pos), legacy_cook_time)
        status = ""
        if action == INTERACT:
            changed_held = held(after["players"][i]) != item
            changed_at_target = object_contents(objects0.get(pos)) != object_contents(objects1.get(pos))
            success = changed_held or (changed_at_target and not shared_interact)
            if success:
                status = "effective"
            elif shared_interact:
                status = "contested"
            elif tile == "P" and item == "dish" and (pot_cooking or cooking(objects1.get(pos), legacy_cook_time)):
                status = "cooking_wait"
            elif tile in (" ", "outside"):
                status = "facing_floor"
            elif tile in ("O", "D", "T") and item:
                status = "hands_full_at_dispenser"
            elif tile == "S" and item != "soup":
                status = "serving_without_soup"
            elif tile == "P" and item in (None, "soup"):
                status = "incompatible_pot_item"
            elif tile == "X":
                status = "counter_no_transfer"
            else:
                status = "pot_not_available"
        rows.append(dict(
            tile=tile, target=pos, held=item, interaction=status,
            suspected=status not in ("", "effective", "contested", "cooking_wait"),
            cooking_wait=action == STAY and item == "dish" and pot_cooking,
            collision_block=conflict and attempted[i] != positions[i] and
            tuple(after["players"][i]["position"]) == positions[i],
            moved=tuple(after["players"][i]["position"]) != positions[i],
        ))
    return rows


def player_metrics(steps, events, repeat_window):
    """Aggregate one trial/seat. Missing or virtual steps break interval calculations."""
    n = len(steps)
    counts = Counter(s["interaction"] for s in steps)
    ecounts = Counter(events.values())
    interactions = n - counts[""]
    errors = sum(s["suspected"] for s in steps)
    active_intervals, pauses, prep, serve = [], [], [], []
    prev_active = last_error = None
    run = 0
    previous_t = None
    carried_from = None
    repeats = candidates = 0
    for s in steps:
        t = s["t"]
        if previous_t is not None and t != previous_t + 1:
            prev_active = last_error = carried_from = None
            run = 0
        previous_t = t
        if s["action"] == STAY and not s["cooking_wait"]:
            run += 1
        else:
            if run and prev_active is not None:
                pauses.append(run)
            run = 0
        if s["action"] != STAY:
            if prev_active is not None:
                active_intervals.append(t - prev_active)
            prev_active = t
        if s["interaction"]:
            if s["suspected"]:
                signature = (s["tile"], s["held"], s["interaction"])
                if last_error and t - last_error[0] <= repeat_window:
                    candidates += 1
                    repeats += signature == last_error[1]
                last_error = (t, signature)
            else:
                last_error = None
        event = events.get(t)
        if event in ("pickup_onion_from_O", "SOUP_PICKUP"):
            carried_from = (t, event)
        elif (event in PROGRESS or s.get("held_changed")) and carried_from:
            start, start_event = carried_from
            if (start_event, event) == ("pickup_onion_from_O", "PLACEMENT_IN_POT"):
                prep.append(t - start)
            if (start_event, event) == ("SOUP_PICKUP", "delivery"):
                serve.append(t - start)
            carried_from = None
    onion = sum(ecounts[e] for e in ONION)
    dish = sum(ecounts[e] for e in DISH)
    return dict(
        steps=n, interact=interactions, effective_interact=counts["effective"],
        invalid_interact=interactions - counts["effective"], suspected_errors=errors,
        contested_interact=counts["contested"], premature_pot_interact=counts["cooking_wait"],
        repeats=repeats, repeat_pairs=candidates, onion_events=onion, dish_events=dish,
        pot_placements=ecounts["PLACEMENT_IN_POT"], soup_pickups=ecounts["SOUP_PICKUP"],
        deliveries=ecounts["delivery"], active_steps=sum(s["action"] != STAY for s in steps),
        moved_steps=sum(s["moved"] for s in steps),
        collision_blocks=sum(s["collision_block"] for s in steps),
        cooking_wait_steps=sum(s["cooking_wait"] for s in steps),
        prep_cycle_n=len(prep), prep_cycle_sum=sum(prep),
        delivery_cycle_n=len(serve), delivery_cycle_sum=sum(serve),
        action_interval_n=len(active_intervals), action_interval_sum=sum(active_intervals),
        pause_n=len(pauses), pause_sum=sum(pauses),
        **{f"interaction_{k}": counts[k] for k in (
            "facing_floor", "hands_full_at_dispenser", "serving_without_soup",
            "incompatible_pot_item", "counter_no_transfer", "pot_not_available",
        )},
    )


def derived_metrics(counts):
    d = counts
    return dict(
        invalid_interaction_rate=ratio(d["invalid_interact"], d["interact"]),
        suspected_error_rate=ratio(d["suspected_errors"], d["steps"]),
        repeated_error_rate=ratio(d["repeats"], d["repeat_pairs"]),
        prep_cycle_steps=ratio(d["prep_cycle_sum"], d["prep_cycle_n"]),
        delivery_cycle_steps=ratio(d["delivery_cycle_sum"], d["delivery_cycle_n"]),
        action_interval_steps=ratio(d["action_interval_sum"], d["action_interval_n"]),
        pause_steps=ratio(d["pause_sum"], d["pause_n"]),
        pot_placements_per_100_steps=100 * ratio(d["pot_placements"], d["steps"]),
        deliveries_per_100_steps=100 * ratio(d["deliveries"], d["steps"]),
        onion_share=ratio(d["onion_events"], d["onion_events"] + d["dish_events"]),
        collision_block_rate=ratio(d["collision_blocks"], d["steps"]),
        cooking_wait_rate=ratio(d["cooking_wait_steps"], d["steps"]),
        active_rate=ratio(d["active_steps"], d["steps"]),
    )
