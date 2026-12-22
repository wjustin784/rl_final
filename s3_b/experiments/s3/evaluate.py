"""Run frozen S2 policies against S3 action-reliability partners."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
from pathlib import Path
import random
import shlex
import socket
import sys

import numpy as np
import pandas as pd
import torch

from experiments import harness
from .metrics import (
    INTERACT, PROGRESS, STAY, derived_metrics, held, object_map, player_metrics, target, terrain, transition,
)
from .human import sha256_file

ACTION_INDEX = harness.Action.ACTION_TO_INDEX
NOISE_MODELS = {"uniform_other", "interaction_slip"}
TASK_EVENTS = (*harness.ONION_SIDE, *harness.DISH_SIDE)


class ReliabilityPartner:
    """Sample execution slips after the original partner chooses a primitive action."""
    def __init__(self, script, probability, seed, model):
        self.policy = harness.sa.SCRIPT_AGENTS[script]()
        self.probability = probability
        self.rng = random.Random(seed)
        self.model = model

    def reset(self, mdp, state, seat):
        self.policy.reset(mdp, state, seat)

    def step(self, mdp, state, seat, before, grid):
        failures = harness.SafeAgent.failures
        intended = self.policy.step(mdp, state, seat)
        failed = harness.SafeAgent.failures != failures
        task = getattr(getattr(self.policy, "inner", self.policy), "_current_period_name", None)
        # Consume the same two draws per step across rates and trajectories.
        draw, alternative = self.rng.random(), self.rng.randrange(len(ACTION_INDEX) - 1)
        if self.model == "uniform_other":
            candidate = [a for a in harness.Action.ALL_ACTIONS if a != intended][alternative]
        else:
            candidate = self.interaction_slip(intended, before, seat, grid)
        eligible = candidate != intended and not failed
        executed = candidate if eligible and draw < self.probability else intended
        return intended, executed, eligible, failed, task

    @staticmethod
    def interaction_slip(intended, before, seat, grid):
        if intended == INTERACT:
            return STAY
        if intended == STAY:
            return intended
        player = before["players"][seat]
        pos = target(player)
        tile = terrain(grid, pos)
        occupied = pos in object_map(before)
        holding = held(player) is not None
        item = held(player)
        incompatible = (
            (tile in ("O", "D", "T") and holding)
            or (tile == "P" and item in (None, "soup"))
            or (tile == "S" and item != "soup")
        )
        if incompatible or tile == " " or (tile == "X" and occupied == holding):
            return INTERACT
        return intended


def network_action(net, obs, avail, seat):
    action = net.step(
        np.asarray(obs[seat])[None], [(0, seat)], deterministic=False,
        available_actions=np.asarray(avail[seat])[None],
    )
    return harness.Action.INDEX_TO_ACTION[int(np.asarray(action).reshape(-1)[0])]


def task_event(shaped):
    return next((event for event in TASK_EVENTS if shaped[event]), None)


def count_takeovers(progress, seat, complete_steps, window):
    """Match each lost task/target to its first later completion, once only."""
    pending = {}
    outcomes = dict(takeover_opportunities=0, ego_takeovers=0, partner_retries=0, unresolved_losses=0,
                    superseded_losses=0, right_censored_losses=0)
    for t, actual, loss in progress:
        for key, lost_at in list(pending.items()):
            if t - lost_at > window:
                outcomes["unresolved_losses"] += 1
                del pending[key]
        for who, key in enumerate(actual):
            if key in pending:
                outcomes["ego_takeovers" if who == seat else "partner_retries"] += 1
                del pending[key]
        if loss and loss not in actual:
            if loss in pending:
                outcomes["superseded_losses"] += 1
            else:
                outcomes["takeover_opportunities"] += 1
                pending[loss] = t
    for t in pending.values():
        outcomes["unresolved_losses" if complete_steps - 1 - t >= window else "right_censored_losses"] += 1
    return outcomes


def run_episode(env, ego_spec, net, ego_seat, noise, seed, settings, log):
    partner_seat = 1 - ego_seat
    noise_seed = seed ^ 0x33B5A55A
    env.seed(seed)
    obs, _, avail = env.reset()
    mdp = env.base_env.mdp
    grid = mdp.terrain_mtx
    partner = ReliabilityPartner(settings["baseline_partner"], noise, noise_seed, settings["noise_model"])
    ego = harness.sa.SCRIPT_AGENTS[ego_spec["script"]]() if "script" in ego_spec else None
    safe_at_start = harness.SafeAgent.failures
    for seat in (0, 1):
        if seat == partner_seat:
            partner.reset(mdp, env.base_env.state, seat)
        elif ego is not None:
            ego.reset(mdp, env.base_env.state, seat)
        else:
            net.reset(1, 2)
            net.register_control_agent(0, seat)

    records, events = [[], []], [{}, {}]
    progress = []
    task_steps = {"onion": 0, "dish": 0, "other": 0}
    eligible_count = changes = introduced_invalid = introduced_suspected = lost_count = extra_effect = 0
    for t in range(harness.EPISODE_LENGTH):
        old_state = env.base_env.state
        before = old_state.to_dict()
        acts = [None, None]
        for seat in (0, 1):
            if seat == partner_seat:
                intended, acts[seat], eligible, fallback, task = partner.step(mdp, old_state, seat, before, grid)
            elif ego is not None:
                acts[seat] = ego.step(mdp, old_state, seat)
            else:
                acts[seat] = network_action(net, obs, avail, seat)
        actual = tuple(acts)
        changed = actual[partner_seat] != intended
        clean_actions = list(acts)
        clean_actions[partner_seat] = intended
        clean_event = None
        if changed:
            # One-step counterfactual given the same pre-state and the same ego action.
            _, cf = mdp.get_state_transition(old_state, tuple(clean_actions))
            clean_event = task_event(cf["shaped_info_by_agent"][partner_seat])
        obs, _, _, done, info, avail = env.step([[ACTION_INDEX[a]] for a in actual])
        after = env.base_env.state.to_dict()
        shaped = info["shaped_info_by_agent"]
        rewards = info["sparse_r_by_agent"]
        observed = [task_event(s) for s in shaped]
        detail = transition(before, after, actual, grid, mdp.soup_cooking_time)
        partner_detail = detail[partner_seat]
        fault = changed and actual[partner_seat] == INTERACT and partner_detail["interaction"] != "effective"
        loss = clean_event if changed and clean_event in PROGRESS and clean_event != observed[partner_seat] else None
        eligible_count += eligible
        changes += changed
        introduced_invalid += fault
        introduced_suspected += fault and partner_detail["suspected"]
        lost_count += bool(loss)
        extra_effect += changed and actual[partner_seat] == INTERACT and partner_detail["interaction"] == "effective"
        task_steps["onion" if task and "onion" in task else "dish" if task and "soup" in task else "other"] += 1
        hits = [(e, detail[i]["target"]) if e in PROGRESS else None for i, e in enumerate(observed)]
        progress.append((t, hits, (loss, partner_detail["target"]) if loss else None))
        for i, d in enumerate(detail):
            if observed[i]:
                events[i][t] = observed[i]
            records[i].append(dict(
                **d, t=t, action=actual[i], held_changed=held(before["players"][i]) != held(after["players"][i]),
            ))
        log.write(json.dumps(dict(
            seed=seed, step=t, ego_seat=ego_seat, partner_task=task,
            intended_joint_action=clean_actions, executed_joint_action=actual,
            eligible=eligible, partner_safe_fallback=fallback, changed=changed,
            state=before, next_state=after, events=observed, interaction=[x["interaction"] for x in detail],
            partner_counterfactual_event=clean_event, partner_lost_progress=loss,
            introduced_invalid=bool(fault), introduced_suspected=bool(fault and partner_detail["suspected"]),
            sparse_reward=int(sum(rewards)),
        ), separators=(",", ":")) + "\n")
        if done[0]:
            break

    steps = t + 1
    result = dict(
        seed=seed, noise_seed=noise_seed, steps=steps, reward=float(info["episode"]["ep_sparse_r"]),
        noise_eligible_steps=eligible_count, replaced_actions=changes, noise_realized_rate=changes / steps,
        introduced_invalid=introduced_invalid, introduced_suspected=introduced_suspected,
        lost_partner_progress=lost_count, introduced_effective_interact=extra_effect,
        safe_fallbacks=harness.SafeAgent.failures - safe_at_start,
        partner_task_onion_share=task_steps["onion"] / steps,
        **count_takeovers(progress, ego_seat, steps, settings["compensation_window_steps"]),
    )
    for label, i in (("ego", ego_seat), ("partner", partner_seat)):
        m = player_metrics(records[i], events[i], settings["repeat_window_steps"])
        result.update({f"{label}_{k}": v for k, v in (m | derived_metrics(m)).items()})
    return result


def run_cell(job):
    name, noise, seat, settings, output = job
    spec = settings["egos"][name]
    net = None if "script" in spec else harness.load_policy(spec["config"], spec["actor"])
    env = harness.make_env(settings["layout"], seed=settings["seed_start"])
    if env.agent_idx != 0:
        raise RuntimeError("S3 traces assume simulator and action slots use the same seat index")
    path = output / "traces" / f"{name}_{noise}_seat{seat}.jsonl.gz"
    rows = []
    try:
        with gzip.open(path, "xt", compresslevel=3) as log:
            for seed in range(settings["seed_start"], settings["seed_start"] + settings["seeds"]):
                r = run_episode(env, spec, net, seat, noise, seed, settings, log)
                rows.append(dict(
                    layout=settings["layout"], ego=name, control=spec["control"], noise=noise,
                    ego_seat=seat, trace=str(path.relative_to(output)), **r,
                ))
    finally:
        env.close()
    print(f"{name} noise={noise} seat={seat} episodes={len(rows)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("pilot.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, help="Override number of paired rollout seeds")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--egos", nargs="+", help="Subset of IDs from the config")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if args.egos:
        config["egos"] = {k: config["egos"][k] for k in args.egos}
    rates = config["noise_levels"]
    if (config["noise_model"] not in NOISE_MODELS or not rates or len(rates) != len(set(rates))
            or any(not 0 <= p <= 1 for p in rates) or 0 not in rates
            or config["interaction_noise"] not in rates or config["interaction_noise"] == 0
            or config["seeds"] < 1 or args.workers < 1 or not config["egos"]
            or not 0 <= config["seed_start"] < config["seed_start"] + config["seeds"] <= 2**32
            or set(config["seats"]) != {0, 1} or len(config["seats"]) != 2):
        parser.error("Expected unique probabilities including baseline and a positive 2×2 level, valid seeds and both seats")
    pool = Path(harness.POOL)
    checkpoints = {
        str(pool / spec[k]): sha256_file(pool / spec[k])
        for spec in config["egos"].values() if "script" not in spec for k in ("config", "actor")
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "traces").mkdir()
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    manifest = dict(
        command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        host=socket.gethostname(), python=sys.version, torch=torch.__version__, numpy=np.__version__,
        episode_length=harness.EPISODE_LENGTH, checkpoints_sha256=checkpoints,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(name, p, seat, config, args.out) for name, p, seat in product(config["egos"], rates, config["seats"])]
    # First cell also warms the planner cache before any workers start.
    all_rows = run_cell(jobs[0])
    if args.workers == 1:
        for job in jobs[1:]:
            all_rows.extend(run_cell(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            for rows in workers.map(run_cell, jobs[1:]):
                all_rows.extend(rows)
    pd.DataFrame(all_rows).to_csv(args.out / "episodes.csv", index=False)


if __name__ == "__main__":
    main()
