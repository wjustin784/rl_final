"""Post-confirmation ablation of one backup decision from an identical game state."""
import argparse
from itertools import product
import gzip
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from experiments import harness
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
from ..evaluate import task_event
from ..metrics import held, object_map
from .agents import Delay, KitchenPolicy
from .effects import seed_interval, traces
from .routes import eta_to_task, pot_count, stations


def actionable(s, seat, grid):
    pots = stations(grid, "P")
    objects = object_map(s)
    a, b = s["players"][seat], s["players"][1-seat]
    if held(a) is not None or held(b) != "onion" or any(pot_count(objects.get(p)) >= 3 for p in pots):
        return False
    for p in pots:
        if pot_count(objects.get(p)) == 2:
            eta = eta_to_task(grid, s, seat, "prep", p, objects=objects)
            if eta is not None and eta <= 12:
                return True
    return False


def rollout(mdp, start, seat, seed, grid, help_now, slow, horizon, log, meta):
    state = OvercookedState.from_dict(start)
    cook = mdp.soup_cooking_time
    serve = KitchenPolicy(grid, cook, "serve", True)
    prep = KitchenPolicy(grid, cook, "prep", True)
    delay = Delay("prep", 0.40 if slow else 0.0, seed)
    remaining_help = help_now
    reward = own_service = ego_placement = prep_taken = 0
    first_full = None
    for t in range(horizon):
        s = state.to_dict()
        a = [None, None]
        a[seat] = serve.step(s, seat, remaining_help and t < 16)
        intended = prep.step(s, 1-seat)
        a[1-seat], reason = delay.step(s, 1-seat, grid, intended, cook)
        state, d = mdp.get_state_transition(state, tuple(a))
        successor = state.to_dict()
        if held(s["players"][seat]) is None and held(successor["players"][seat]) == "onion":
            prep_taken += 1
            remaining_help = False
        if first_full is None and any(pot_count(o) == 3 for o in successor["objects"] if o["name"] == "soup"):
            first_full = t + 1
        events = [task_event(x) for x in d["shaped_info_by_agent"]]
        raw_reward = int(sum(d["sparse_reward_by_agent"]))
        reward += raw_reward
        own_service += events[seat] == "delivery"
        ego_placement += events[seat] == "PLACEMENT_IN_POT"
        log.write(json.dumps(meta | dict(help=help_now, slow=slow, step=t, state=s, next_state=successor,
                                         actual=a, intended_partner=intended, reason=reason, events=events,
                                         reward=raw_reward), separators=(",", ":")) + "\n")
    return meta | dict(help=help_now, slow=slow, reward=reward, service=own_service,
                       placements=ego_placement, acquired=prep_taken, time_to_full=first_full or horizon+1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-seeds", type=int)
    p.add_argument("--official-r", action="store_true", help="Use varied starting states from the two official R anchors")
    a = p.parse_args()
    episodes = pd.read_csv(a.source / "episodes.csv")
    e = episodes.query('group == "R"') if a.official_r else episodes.query(
        'ego == "service_only" and partner == "base"'
    )
    selected_seeds = set(sorted(e.seed.unique())[:a.max_seeds])
    # Choose the first eligible state in each fixed 100-step block,
    # leaving at least 60 steps within the normal episode horizon.
    env = harness.make_env("random1", seed=0)
    mdp = env.base_env.mdp
    grid = tuple("".join(r) for r in mdp.terrain_mtx)
    a.out.mkdir(parents=True, exist_ok=False)
    rows, sites = [], []
    with gzip.open(a.out / "branches.jsonl.gz", "xt", compresslevel=3) as log:
        for row, fs in traces(a.source, e):
            if row.seed not in selected_seeds:
                continue
            for block in range(4):
                selected = next((x for x in fs[block*100:min((block+1)*100, 341)]
                                 if actionable(x["state"], row.seat, grid)), None)
                if selected is None:
                    continue
                unit = str(row.family) if a.official_r else str(row.seed)
                meta = dict(seed=row.seed, seat=row.seat, block=block, source_step=selected["step"],
                            parent=row.trace, unit=unit)
                sites.append(meta | dict(state=selected["state"]))
                seed = (int(row.seed) * 1103515245 + 31 * block + int(row.seat)) % 2**32
                if a.official_r:
                    seed ^= zlib.crc32(row.trace.encode())
                for help_now, slow in product((False, True), repeat=2):
                    rows.append(rollout(mdp, selected["state"], row.seat, seed, grid, help_now, slow, 60, log, meta))
    env.close()
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "episodes.csv", index=False)
    with (a.out / "sampled_states.jsonl").open("w") as f:
        for site in sites:
            f.write(json.dumps(site) + "\n")
    d.groupby(["help", "slow"])[["reward", "service", "placements", "acquired", "time_to_full"]].mean().to_csv(
        a.out / "cells.csv")
    templates = {
        (site["seat"], json.dumps(dict(
            players=site["state"]["players"], objects=sorted(site["state"]["objects"], key=lambda o: o["position"])
        ), sort_keys=True))
        for site in sites
    }
    (a.out / "sample_summary.json").write_text(json.dumps(dict(
        source=str(a.source), sites=len(sites), state_templates=len(templates),
        continuations=len(d), resampling_unit="R bias family" if a.official_r else "seed",
    ), indent=2) + "\n")
    rng = np.random.default_rng(63462)
    n = d.unit.nunique()
    all_rows = []
    boot = rng.integers(n, size=(3000, n))
    for m in ("reward", "placements", "service", "time_to_full"):
        # seed_interval aggregates the first index called seed. Here the
        # label encodes the chosen cluster (rollout seed or bias family).
        x = d.rename(columns={"seed": "rollout_seed", "unit": "seed"}).pivot(
            index=["seed", "rollout_seed", "parent", "seat", "block"], columns=["slow", "help"], values=m
        )
        normal = x[False, True] - x[False, False]
        slow = x[True, True] - x[True, False]
        for name, series in (("normal_help", normal), ("slow_help", slow), ("interaction", slow-normal)):
            all_rows.append(dict(metric=m, contrast=name, **seed_interval(series, boot), units=n, sites=len(x)))
    pd.DataFrame(all_rows).to_csv(a.out / "effects.csv", index=False)
    print(f"{len(sites)} matched branch points; {len(d)} continuations.")


if __name__ == "__main__":
    main()
