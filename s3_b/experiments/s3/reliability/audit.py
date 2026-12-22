"""Offline reliability measurement on original human and simulator transitions."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import ast
import gzip
import json
from pathlib import Path
import random
import shlex
import subprocess
import sys

import pandas as pd

from ..human import DEFAULT_SOURCE, read_trials, sha256_file
from ..metrics import INTERACT, STAY, held, object_map, target, terrain
from ..research.observations import human_frames, read_trace
from ..research.routes import DIRECTIONS, OUTCOMES, STAGES, goals, oriented, pot_count, route, stations
from ..metrics import offset

STRICT = {"facing_floor", "hands_full_at_dispenser", "serving_without_soup", "incompatible_pot_item"}
HORIZON = 30


def context(grid, f, seat, cook):
    p = f.state["players"][seat]
    o = object_map(f.state)
    pos = target(p)
    tile = terrain(grid, pos)
    item = held(p)
    if tile in (" ", "outside"):
        return "facing_floor"
    if tile in ("O", "T", "D") and item:
        return "hands_full_at_dispenser"
    if tile == "S" and item != "soup":
        return "serving_without_soup"
    if tile == "X" and bool(item) == (pos in o):
        return "counter_no_transfer"
    if tile == "P":
        if item in (None, "soup"):
            return "incompatible_pot_item"
        if item == "dish" and pos not in goals(grid, o, "plate", cook):
            return "plate_pot_not_ready"
        if item in ("onion", "tomato") and pos not in goals(grid, o, "prep", cook):
            return "ingredient_pot_full"
    return "compatible_or_other"


@lru_cache(maxsize=32500)
def pickup_eta(grid, player_pose, dest, blocked, source_tile):
    """Shortest two-leg prep path with a stationary blocker, including both interactions."""
    start = player_pose, False
    seen = {start}
    queue = [start]
    floor = set(stations(grid, " "))
    pickup = set(stations(grid, source_tile))
    steps = 0
    while queue:
        following = []
        for (pos, rotation), cargo in queue:
            front = offset(pos, rotation)
            if cargo and front == dest:
                return steps + 1
            candidates = []
            if not cargo and front in pickup:
                candidates.append(((pos, rotation), True))
            for d in DIRECTIONS:
                nxt = offset(pos, d)
                if nxt == blocked:
                    continue
                candidates.append(((nxt if nxt in floor else pos, d), cargo))
            for state in candidates:
                if state not in seen:
                    following.append(state)
                    seen.add(state)
        steps += 1
        queue = following
    return None


def affected_task(f, grid, seat, cook):
    """Select a witnessed, unfinished bottleneck compatible with current cargo."""
    p = f.state["players"][seat]
    item = held(p)
    phase = STAGES.get(item)
    if phase is None:
        return None
    objects = object_map(f.state)
    targets = goals(grid, objects, phase, cook)
    if phase == "prep":
        targets = tuple(k for k in targets if pot_count(objects.get(k)) == 2)
    if target(p) in targets:
        dest = target(p)
    else:
        costs = [(eta, k) for k in targets if (eta := route(grid, p, (k,))[0]) is not None]
        if not costs:
            return None
        _, dest = min(costs)
    return phase, dest


def recovery(fs, idx, grid, seat, cook, phase, dest):
    f = fs[idx]
    buddy = 1-seat
    teammate = f.next_state["players"][buddy]
    err_actor = f.next_state["players"][seat]
    carry = held(teammate)
    block = tuple(err_actor["position"])
    own_cargo_eligible = STAGES.get(carry) == phase
    if own_cargo_eligible:
        eta = route(grid, teammate, (dest,), block)[0]
        eta_unblocked = route(grid, teammate, (dest,))[0]
    elif carry is None and phase in ("prep", "plate"):
        source = "O" if phase == "prep" else "D"
        eta = pickup_eta(grid, oriented(teammate), dest, block, source)
        eta_unblocked = pickup_eta(grid, oriented(teammate), dest, None, source)
    else:
        eta = eta_unblocked = None
    objects = object_map(f.next_state)
    # A ready dish task has priority for a free teammate. Keep it recorded
    # separately from incompatible held cargo and path blockage.
    ready_other_work = phase == "prep" and bool(goals(grid, objects, "plate", cook))
    busy = (carry is not None and not own_cargo_eligible) or ready_other_work
    want = OUTCOMES[phase]
    status, lag = "unresolved", None
    successor_span = min(HORIZON, len(fs)-idx-1)
    for g in fs[idx:idx+successor_span+1]:
        actors = [who for who, e in enumerate(g.events) if e == want and target(g.state["players"][who]) == dest]
        if actors:
            status = "self" if actors == [seat] else "teammate" if actors == [buddy] else "simultaneous"
            lag = g.step - f.step
            break
    fixed = successor_span == HORIZON
    if lag is None and not fixed:
        status = "right_censored"
    # Compare with an actual own recovery where available. When the teammate
    # completes it first, this is observed overlap, not a measured own retry time.
    confirmed_path = not busy and eta is not None and status == "self" and eta < lag
    observed_other = status == "teammate" and lag > 0
    potential_unresolved = not busy and eta is not None and status in ("unresolved", "right_censored", "teammate")
    actor = f.state["players"][seat]
    teammate_before = tuple(f.state["players"][buddy]["position"])
    own_eta, action = route(grid, actor, (dest,), teammate_before)
    return dict(
        phase=phase, dest=dest, latency=lag, status=status, followup=successor_span, fixed_followup=fixed,
        teammate_cargo=carry, teammate_eta=eta, optimistic_eta=eta_unblocked, original_task_conflict=busy,
        strict_candidate=confirmed_path, observed_teammate_first=observed_other, unknown_own_recovery=potential_unresolved,
        path_blocked=(eta is None and eta_unblocked is not None),
        own_eta=own_eta, can_advance_direct_route=action is not None and action != INTERACT,
    )


def attach_controls(fs, grid, seat, cook, episodes):
    used = set()
    ctx_by_idx = {}
    for row in episodes:
        eta = row["own_eta"]
        row.update(control_step=None, control_latency=None, control_fixed=False)
        if eta is None or not row["can_advance_direct_route"]:
            continue
        task = row["phase"], row["dest"]
        for i in sorted(range(len(fs)), key=lambda j: abs(fs[j].step - row["step"])):
            f = fs[i]
            if i in used or abs(f.step - row["step"]) < HORIZON or (len(fs)-1-i >= HORIZON) != row["fixed_followup"]:
                continue
            if f.actions[seat] in (INTERACT, STAY) or STAGES.get(held(f.state["players"][seat])) != task[0]:
                continue
            if i not in ctx_by_idx:
                ctx_by_idx[i] = context(grid, f, seat, cook), affected_task(f, grid, seat, cook)
            if ctx_by_idx[i] != (row["context"], task):
                continue
            dist, _ = route(grid, f.state["players"][seat], (task[1],), tuple(f.state["players"][1-seat]["position"]))
            if dist is None or abs(dist-eta)>1:
                continue
            c = recovery(fs, i, grid, seat, cook, *task)
            row.update(control_step=f.step, control_latency=c["latency"], control_fixed=c["fixed_followup"])
            used.add(i)
            break


def profile(fs, grid, seat, meta, cases, rng, cook):
    counts = Counter()
    strata = defaultdict(Counter)
    pending = {}
    episodes = []
    for idx, f in enumerate(fs):
        a = f.details[seat]
        ctx = context(grid, f, seat, cook)
        action = f.actions[seat]
        interaction = action == INTERACT
        invalid = interaction and a["interaction"] != "effective"
        suspect = a["suspected"]
        active = action != STAY
        c = strata[(ctx, held(f.state["players"][seat]) or "empty")]
        vals = dict(steps=1, active=active, interactions=interaction, invalid=invalid, suspected=suspect,
                    strict=suspect and a["interaction"] in STRICT, contested=a["interaction"] == "contested",
                    cooking=a["interaction"] == "cooking_wait")
        for k, v in vals.items():
            counts[k] += v
            c[k] += v
        if interaction:
            kind = a["interaction"]
            counts["kind_" + kind] += 1
            key = meta["group"], kind
            if key[0] in ("Human", "R"):
                bucket = cases.setdefault(key, [0, []])
                bucket[0] += 1
                n = rng.randrange(bucket[0])
                if n < 3:
                    payload = meta | dict(step=f.step, context=ctx, code=kind,
                                         actions=f.actions, details=a, events=f.events, state=f.state, next_state=f.next_state)
                    if len(bucket[1]) < 3:
                        bucket[1].append(payload)
                    else:
                        bucket[1][n] = payload
        affected = affected_task(f, grid, seat, cook) if suspect else None
        if affected is None:
            continue
        phase, dest = affected
        if pending.get(affected, -1) >= f.step:
            continue
        r = recovery(fs, idx, grid, seat, cook, phase, dest)
        pending[affected] = f.step + (r["latency"] if r["latency"] is not None else r["followup"])
        episodes.append(meta | dict(step=f.step, kind=a["interaction"], context=ctx,
                                    strict_type=a["interaction"] in STRICT, **r))
    attach_controls(fs, grid, seat, cook, episodes)
    return meta | dict(counts), [meta | dict(context=k[0], cargo=k[1], **v) for k, v in strata.items()], episodes


def sim_traces(run, group, filters=False, layout="random1"):
    p = Path(run)
    d = pd.read_csv(p / "episodes.csv")
    if filters:
        d = d[d.group.eq(group)]
    if group == "B":
        d = d[d.partner.isin(("ring_b", "path_b"))]
    grid_path = Path("experiments/external/ZSC-Eval/zsceval/envs/overcooked/overcooked_ai_py/data/layouts") / f"{layout}.layout"
    spec = ast.literal_eval(grid_path.read_text())
    grid = tuple("".join(" " if ch.isdigit() else ch for ch in ln.strip()) for ln in spec["grid"].splitlines())
    for trace, meta in d.groupby("trace"):
        by_seed = meta.set_index("seed")
        for seed, fs in read_trace(p / trace, grid, spec["cook_time"]):
            row = by_seed.loc[seed]
            seat = 1 - int(row.seat)
            label = "coordination_ring" if layout == "random1" else layout
            yield fs, grid, spec["cook_time"], seat, dict(
                group=group, layout=label, actor=row.partner, unit=str(row.family) if group.startswith("R") else str(seed),
                anchor=row.ego, game=int(seed), seat=seat, window=0,
            )


def scan(args):
    rng = random.Random(31647)
    src = read_trials(args.human)
    cases, players, exposure, delays = {}, [], [], []
    mapping_grid = {}

    def add(fs, grid, cook, seat, meta):
        if mapping_grid.setdefault(meta["layout"], grid) != grid:
            raise ValueError(f"Unmatched geometry: {meta['layout']}")
        p, e, r = profile(fs, grid, seat, meta, cases, rng, cook)
        players.append(p)
        exposure.extend(e)
        delays.extend(r)

    for (layout, trial), d in src[src.player_0_is_human & src.player_1_is_human].groupby(["layout_name", "trial_id"]):
        if args.smoke and layout != "coordination_ring":
            continue
        grid, fs = human_frames(d)
        ids = [int(d[f"player_{s}_id"].iloc[0]) for s in (0, 1)]
        unit = "-".join(map(str, sorted(ids)))
        for window in range(min(len(fs)//400, 1) if args.smoke else len(fs)//400):
            for seat in (0, 1):
                add(fs[window*400:(window+1)*400], grid, 20, seat, dict(
                    group="Human", layout=layout, actor=ids[seat], unit=unit,
                    anchor="human", game=int(trial), seat=seat, window=window,
                ))
        if args.smoke:
            break
    sources = [(args.reference, "R", True, "random1"), (args.b, "B", False, "random1")]
    if args.extra_r:
        sources.append((args.extra_r, "R", True, args.extra_layout))
    if args.unmasked:
        sources.append((args.unmasked, "R no mask", True, "random1"))
    for source, group, filt, layout in sources:
        for i, z in enumerate(sim_traces(source, group, filt, layout)):
            add(*z)
            if args.smoke and i == 1:
                break

    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(players).fillna(0).to_csv(args.out/"player_windows.csv", index=False)
    pd.DataFrame(exposure).to_csv(args.out/"context_exposure.csv", index=False)
    pd.DataFrame(delays).to_csv(args.out/"task_recovery.csv", index=False)
    with gzip.open(args.out/"audit_cases.jsonl.gz", "wt") as out:
        for _, (_, rows) in sorted(cases.items()):
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False)+"\n")
    (args.out/"manifest.json").write_text(json.dumps(dict(
        command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        source_sha256=sha256_file(args.human), git=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip(), windows=len(players), cases=sum(len(x[1]) for x in cases.values()),
        diagnostic_seed=31647, recovery_limit=HORIZON,
    ), indent=2)+"\n")
    print(f"{len(players)} windows, {len(delays)} task-linked groups, {sum(len(x[1]) for x in cases.values())} audited transitions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--human", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--extra-r", type=Path)
    p.add_argument("--extra-layout", default="random3")
    p.add_argument("--unmasked", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    scan(p.parse_args())


if __name__ == "__main__":
    main()
