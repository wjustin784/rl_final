"""Shared estimands for human and simulated Overcooked trajectories."""
import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import gzip
from itertools import groupby
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import pandas as pd

from experiments.human_roles import human_events
from ..human import DEFAULT_SOURCE, action_pair, is_virtual, read_trials, sha256_file
from ..metrics import INTERACT, STAY, held, object_map, target, terrain, transition
from .routes import OUTCOMES, STAGES, eta_to_task, goals, route


@dataclass(frozen=True)
class Frame:
    step: int
    state: dict
    next_state: dict
    actions: tuple
    events: tuple
    details: tuple
    lost: str = ""
    cue: str = ""


def frame(t, before, after, actions, events, grid, cook_time, lost="", cue=""):
    actions = action_pair(actions)
    return Frame(t, before, after, actions, events, transition(before, after, actions, grid, cook_time), lost, cue)


def human_frames(d):
    grid = tuple(r.replace("1", " ").replace("2", " ") for r in ast.literal_eval(d.layout.iloc[0]))
    d = d.sort_values("cur_gameloop", kind="stable")
    states = [json.loads(x) for x in d.state]
    actions = [action_pair(x) for x in d.joint_action]
    steps = d.cur_gameloop.astype(int).tolist()
    keep = [i for i in range(len(steps)) if not (
        i + 1 < len(steps) and steps[i] == steps[i + 1]
        and is_virtual(states[i], states[i + 1], actions[i], grid)
    )]
    if len({steps[i] for i in keep}) != len(keep):
        raise ValueError(f"Ambiguous game-loop duplication in trial {d.trial_id.iloc[0]}")
    d = d.iloc[keep]
    e = {(k - 1, p): ev for k, p, ev in human_events(d, grid)}
    pairs = zip(keep, keep[1:])
    return grid, [frame(steps[i], states[i], states[j], actions[i],
                        tuple(e.get((k, seat)) for seat in (0, 1)), grid, 20)
                  for k, (i, j) in enumerate(pairs) if steps[j] == steps[i] + 1]


def read_trace(path, grid, cook_time):
    with gzip.open(path, "rt") as handle:
        payloads = map(json.loads, handle)
        for seed, seq in groupby(payloads, key=lambda row: row["seed"]):
            yield seed, [
                frame(row["step"], row["state"], row["next_state"], row["executed_joint_action"],
                      tuple(row["events"]), grid, cook_time, row.get("partner_lost_progress") or "",
                      row.get("ego_cue") or "")
                for row in seq
            ]


def cargo_stages(frames, grid, seat, cook_time):
    """Track every carried stage including left/right censoring and handoff exits."""
    episodes = []
    carry = None
    by_step = {f.step: f for f in frames}
    for f in frames:
        p = f.state["players"][seat]
        item = held(p)
        stage = STAGES.get(item)
        if stage is None:
            continue
        if carry is not None and (carry["last"] + 1 != f.step or carry["stage"] != stage):
            episodes.append(carry | {"end": "censored_gap"})
            carry = None
        if carry is None:
            prev = by_step.get(f.step - 1)
            acquisition = prev and held(prev.state["players"][seat]) != item
            source = terrain(grid, target(prev.state["players"][seat])) if acquisition else "unknown"
            carry = dict(
                first=f.step, stage=stage, start_pose=p, source=source, left_censored=not bool(acquisition),
                steps=0, available=0, stays_available=0, unavailable_stay=0,
                moves=0, collisions=0, suspected=0, eta_first_available=None,
            )
        carry["last"] = f.step
        carry["steps"] += 1
        eligible = goals(grid, object_map(f.state), stage, cook_time)
        eta, _ = route(grid, p, eligible)
        detail = f.details[seat]
        if eta is not None:
            carry["available"] += 1
            carry["stays_available"] += f.actions[seat] == STAY
            if carry["eta_first_available"] is None:
                carry["eta_first_available"] = eta
        else:
            carry["unavailable_stay"] += f.actions[seat] == STAY
        carry["moves"] += detail["moved"]
        carry["collisions"] += detail["collision_block"]
        carry["suspected"] += detail["suspected"]
        if held(f.next_state["players"][seat]) == item:
            continue
        pos = target(p)
        optimal, _ = route(grid, carry["start_pose"], (pos,))
        completed = f.events[seat] == OUTCOMES[stage]
        counter = terrain(grid, pos) == "X"
        episodes.append(carry | dict(
            end="completed" if completed else "counter_drop" if counter else "other_exit",
            goal=pos, optimal=optimal if completed else None,
            excess_steps=carry["steps"] - optimal if completed and optimal is not None else None,
        ))
        carry = None
    if carry is not None:
        episodes.append(carry | {"end": "censored_end"})
    for row in episodes:
        row.pop("start_pose")
    return episodes


def errors(frames, grid, seat, cook_time, window=20):
    """Describe repeated ineffective inputs and observable clearance, without assigning intent."""
    episodes = []
    current = None
    for idx, f in enumerate(frames):
        a = f.details[seat]
        if not a["suspected"]:
            if a["interaction"]:
                current = None
            continue
        signature = (a["interaction"], a["target"], a["held"])
        if current and signature == current["signature"] and f.step - current["last"] <= 10:
            current["count"] += 1
            current["last"] = f.step
            continue
        stage = STAGES.get(a["held"])
        actual_stage = bool(stage and goals(grid, object_map(f.state), stage, cook_time))
        self_eta = eta_to_task(grid, f.state, seat, stage, cook_time=cook_time) if actual_stage else None
        other_eta = eta_to_task(grid, f.state, 1-seat, stage, cook_time=cook_time) if actual_stage else None
        current = dict(
            first=f.step, last=f.step, count=1, signature=signature, kind=a["interaction"], tile=a["tile"],
            cargo=a["held"], stage=stage, self_eta=self_eta, other_eta=other_eta,
        )
        episodes.append(current)
    updates = lookups(frames, seat)
    for row in episodes:
        after = [f for f in updates if row["last"] < f.step <= row["last"] + window]
        next_effective = next((f for f in after if f.details[seat]["interaction"] == "effective"), None)
        row["next_effective_gap"] = next_effective.step - row["last"] if next_effective else None
        row["time_censored"] = frames[-1].step < row["last"] + window
        row["first_same_stage"] = ""
        row["first_same_stage_gap"] = None
        row["plausible_gap"] = row["self_eta"] is not None and row["self_eta"] <= window
        if row["plausible_gap"]:
            wanted = OUTCOMES[row["stage"]]
            for f in after:
                owners = tuple(i for i, e in enumerate(f.events) if e == wanted)
                if owners:
                    row["first_same_stage"] = "both" if len(owners) > 1 else "self" if seat in owners else "teammate"
                    row["first_same_stage_gap"] = f.step - row["last"]
                    break
        row.pop("signature")
        row["duration"] = row["last"] - row["first"] + 1
    return episodes


def lookups(frames, seat):
    return [f for f in frames if f.details[seat]["interaction"] == "effective" or any(f.events)]


def profile(frames, grid, cook_time, seat, include_errors=True):
    carries = cargo_stages(frames, grid, seat, cook_time) if frames else []
    counts = Counter(steps=len(frames))
    for f in frames:
        a = f.details[seat]
        counts["interacts"] += f.actions[seat] == INTERACT
        counts["invalid"] += bool(a["interaction"] and a["interaction"] != "effective")
        counts["suspected"] += a["suspected"]
        counts["movement"] += a["moved"]
        counts["activity"] += f.actions[seat] != STAY
        counts["collisions"] += a["collision_block"]
        counts["pot_cooking_stays"] += a["cooking_wait"]
        counts["prep_events"] += f.events[seat] == OUTCOMES["prep"]
        counts["serve_events"] += f.events[seat] == OUTCOMES["serve"]
        if a["suspected"]:
            counts["err_" + a["interaction"]] += 1
    for stage in OUTCOMES:
        all_rows = [r for r in carries if r["stage"] == stage]
        finished = [r for r in all_rows if r["end"] == "completed" and not r["left_censored"] and r["optimal"] is not None]
        counts.update({
            stage + "_attempts": sum(not r["left_censored"] for r in all_rows),
            stage + "_completed": len(finished),
            stage + "_counter_drop": sum(r["end"] == "counter_drop" and not r["left_censored"] for r in all_rows),
            stage + "_left_censored": sum(r["left_censored"] for r in all_rows),
            stage + "_right_censored": sum(r["end"].startswith("censored") for r in all_rows),
            stage + "_excess": sum(r["excess_steps"] for r in finished),
            stage + "_optimal": sum(r["optimal"] for r in finished),
            stage + "_available": sum(r["available"] for r in all_rows),
            stage + "_stays_available": sum(r["stays_available"] for r in all_rows),
            stage + "_unavailable_stays": sum(r["unavailable_stay"] for r in all_rows),
        })
    if include_errors and frames:
        er = errors(frames, grid, seat, cook_time)
    else:
        er = []
    counts["error_groups"] = len(er)
    counts["error_repeated"] = sum(e["count"] > 1 for e in er)
    counts["error_plausible"] = sum(e["plausible_gap"] for e in er)
    counts["error_teammate_first"] = sum(e["first_same_stage"] == "teammate" for e in er)
    return dict(counts), carries, er


def handoff_links(frames, grid, completed_by_seat):
    """Link a deposit and acquisition of the same cargo at the same counter."""
    pending = {}
    by_start = {(p, c["first"]): c for p, rows in completed_by_seat.items() for c in rows}
    for f in frames:
        for p, detail in enumerate(f.details):
            if detail["tile"] != "X" or detail["interaction"] != "effective":
                continue
            old, new = held(f.state["players"][p]), held(f.next_state["players"][p])
            pos = detail["target"]
            if old and not new:
                pending[pos] = (p, old, f.step)
            if not old and new and pos in pending:
                src, item, t = pending.pop(pos)
                if item == new:
                    c = by_start.get((p, f.step + 1))
                    yield dict(step=t, pickup_step=f.step, from_seat=src, to_seat=p, cargo=item, target=pos,
                               pickup_lag=f.step - t, next_stage_end=c["end"] if c else "unobserved")


def human_run(args):
    source = read_trials(args.input)
    source = source[source.player_0_is_human & source.player_1_is_human]
    profile_rows, carry_rows, err_rows, links = [], [], [], []
    for k, ((layout, trial), d) in enumerate(source.groupby(["layout_name", "trial_id"])):
        if args.max_trials is not None and k >= args.max_trials:
            break
        grid, fs = human_frames(d)
        IDs = [int(d[f"player_{i}_id"].iloc[0]) for i in (0, 1)]
        dyad = "-".join(map(str, sorted(IDs)))
        label = dict(layout=layout, trial=trial, dyad=dyad)
        carries = {}
        for seat, player in enumerate(IDs):
            meta = label | dict(seat=seat, player=player)
            p, c, e = profile(fs, grid, 20, seat)
            profile_rows.append(meta | p)
            carries[seat] = c
            carry_rows.extend(meta | row for row in c)
            err_rows.extend(meta | row for row in e)
        links.extend(label | row for row in handoff_links(fs, grid, carries))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("profiles", profile_rows), ("stages", carry_rows), ("errors", err_rows), ("handoffs", links)):
        pd.DataFrame(rows).fillna(0 if name == "profiles" else np.nan).to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "manifest.json").write_text(json.dumps(
        dict(command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
             sha256=sha256_file(args.input), trial_players=len(profile_rows)), indent=2) + "\n")
    print(f"{len(profile_rows)} seat-trials, {len(carry_rows)} carried stages, {len(err_rows)} error groups, {len(links)} counter chains")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-trials", type=int)
    human_run(p.parse_args())


if __name__ == "__main__":
    main()
