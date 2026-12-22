"""Count consequential prep openings and longer repair contexts across human and R play."""
import argparse
import ast
import json
from pathlib import Path

import pandas as pd

from ..human import DEFAULT_SOURCE, read_trials
from ..metrics import held, object_map, target
from .observations import errors, human_frames, read_trace
from .routes import eta_to_task, goals, pot_count, route, stations


def opportunities(fs, grid, seat, cook_time):
    """A distinct carry with a late, reachable one-onion bottleneck.

    Label an opening before examining who completes it. The alternate player
    must have a plausible direct route, and no pot is already ready or cooking.
    """
    first_eta = None
    acquired_t = None
    emitted = False
    pots = stations(grid, "P")
    for i, f in enumerate(fs):
        ply = f.state["players"][seat]
        if held(ply) != "onion":
            first_eta = acquired_t = None
            emitted = False
            continue
        o = object_map(f.state)
        if acquired_t is None:
            acquired_t = f.step
        if emitted:
            continue
        valid = goals(grid, o, "prep", cook_time)
        eta, _ = route(grid, ply, valid)
        if eta is None:
            continue
        if first_eta is None:
            first_eta = eta
        extra = f.step - acquired_t + eta - first_eta
        critical = tuple(p for p in valid if pot_count(o.get(p)) == 2)
        if extra < 4 or not critical or any(pot_count(o.get(k)) == 3 for k in pots):
            continue
        costs = [(eta_to_task(grid, f.state, 1-seat, "prep", p, cook_time, o), p) for p in critical]
        feasible = [(n, p) for n, p in costs if n is not None and n <= 12]
        if not feasible:
            continue
        emitted = True
        lower, pos = min(feasible)
        status, latency = "unresolved", None
        for f2 in fs[i:i+21]:
            if f2.step > f.step + 20:
                break
            for who, e in enumerate(f2.events):
                if e == "PLACEMENT_IN_POT" and target(f2.state["players"][who]) == pos:
                    status, latency = "self" if who == seat else "teammate", f2.step - f.step
                    break
            if latency is not None:
                break
        yield dict(step=f.step, target=pos, carried_age=f.step - acquired_t,
                   excess_to_go=extra, teammate_eta=lower, resolved_by=status, latency=latency,
                   censored=fs[-1].step < f.step + 20)


def collect(fs, grid, seat, cook_time, meta):
    x = [meta | row for row in opportunities(fs, grid, seat, cook_time)]
    groups = errors(fs, grid, seat, cook_time)
    b = [meta | e for e in groups if e["plausible_gap"] and e["other_eta"] is not None and e["other_eta"] <= 20]
    return x, b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="+", type=Path)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    grid_spec = ast.literal_eval(a.grid.read_text())
    grid = tuple("".join(" " if ch.isdigit() else ch for ch in row.strip()) for row in grid_spec["grid"].splitlines())
    cook = grid_spec["cook_time"]
    d = read_trials(DEFAULT_SOURCE)
    d = d[d.layout_name.eq("coordination_ring") & d.player_0_is_human & d.player_1_is_human]
    events, b_rows, exposures = [], [], []

    def store(fs, terrain, seat, cook_time, meta):
        gaps, b = collect(fs, terrain, seat, cook_time, meta)
        events.extend(gaps)
        b_rows.extend(b)
        exposures.append(meta | dict(windows=1, steps=len(fs), openings=len(gaps), b_plausible=len(b)))

    for trial, rows in d.groupby("trial_id"):
        human_grid, fs = human_frames(rows)
        if human_grid != grid:
            raise ValueError("Human and simulated terrain differ. Review the layout correspondence.")
        for window in range(len(fs) // 400):
            block = fs[window*400:(window+1)*400]
            for seat in (0, 1):
                name = str(rows[f"player_{seat}_id"].iloc[0])
                store(block, grid, seat, cook, dict(group="Human", identity=name, ego="human",
                                                   seed=trial, seat=seat, window=window))
    for path in a.run:
        episodes = pd.read_csv(path / "episodes.csv")
        for trace, meta in episodes.groupby("trace"):
            meta = meta.set_index("seed")
            for seed, fs in read_trace(path / trace, grid, cook):
                q = meta.loc[seed]
                seat = 1 - int(q.seat)
                group = q.group if len(a.run) == 1 or path == a.run[0] else f"{path.name}: {q.group}"
                store(fs, grid, seat, cook, dict(group=group, identity=q.partner, ego=q.ego, seed=seed,
                                               seat=seat, window=0))
    a.out.mkdir(parents=True, exist_ok=False)
    d = pd.DataFrame(events)
    b = pd.DataFrame(b_rows)
    e = pd.DataFrame(exposures)
    d.to_csv(a.out / "prep_openings.csv", index=False)
    b.to_csv(a.out / "reachable_error_groups.csv", index=False)
    e.to_csv(a.out / "exposures.csv", index=False)
    keys = ["group", "identity", "ego"]
    both = e.groupby(keys)[["windows", "steps", "openings", "b_plausible"]].sum()
    if not d.empty:
        both = both.join(pd.crosstab([d[k] for k in keys], d.resolved_by).add_prefix("prep_")).fillna(0)
    if not b.empty:
        b["after_four"] = b.next_effective_gap.ge(4) | (b.next_effective_gap.isna() & ~b.time_censored)
        both = both.join(b.groupby(keys).after_four.sum().rename("b_repair_ge4")).fillna(0)
    both.to_csv(a.out / "gap_coverage_by_policy.csv")
    all_groups = both.groupby(level="group").sum()
    for col in ("openings", "b_plausible", "b_repair_ge4"):
        if col in all_groups:
            all_groups[col + "_per_episode"] = all_groups[col] / all_groups.windows
    all_groups.to_csv(a.out / "gap_coverage.csv")
    print(all_groups.round(3).to_string())


if __name__ == "__main__":
    main()
