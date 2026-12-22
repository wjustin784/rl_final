"""Resumable research rollouts for verified R and S3 controlled experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys

import pandas as pd
import torch
import yaml

from experiments import harness
from ..evaluate import ACTION_INDEX, ReliabilityPartner, network_action, task_event
from ..human import sha256_file
from ..metrics import held
from .agents import Delay, HelpPolicy, KitchenPolicy
from .observations import frame, profile


def git_revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def reference(layout):
    from zsceval.utils.bias_agent_vars import LAYOUTS_EXPS, LAYOUTS_KS
    ids = LAYOUTS_EXPS[layout]
    yaml_path = Path(harness.POOL) / layout / "hsp/s1/hsp" / f"benchmarks-s{2*LAYOUTS_KS[layout]}.yml"
    raw = yaml.safe_load(yaml_path.read_text())
    actors = {}
    for i, seed in enumerate(ids, start=1):
        for phase in ("mid", "final"):
            name = f"bias{i}_{phase}"
            spec = raw[name]
            expected = f"{layout}/hsp/s1/hsp/hsp{seed}_{phase}_w0_actor.pt"
            if spec["model_path"]["actor"] != expected or spec["featurize_type"] != "ppo":
                raise ValueError(f"{name} does not match ZSC-Eval's {layout} benchmark generator")
            actors[name] = {"actor": expected, "config": spec["policy_config_path"], "group": "R", "family": seed}
    return actors, str(yaml_path)


def load_network(spec):
    return harness.load_policy(spec["config"], spec["actor"]) if "actor" in spec else None


def reset_bot(net, spec, seat, env, schedules):
    old = env.base_env.state
    mdp = env.base_env.mdp
    grid = tuple("".join(r) for r in mdp.terrain_mtx)
    if net:
        net.reset(1, 2)
        net.register_control_agent(0, seat)
        return lambda state, t, obs, avail: (network_action(net, obs, avail, seat), "")
    if "script" in spec:
        bot = harness.sa.SCRIPT_AGENTS[spec["script"]]()
        bot.reset(mdp, old, seat)
        return lambda state, t, obs, avail: (bot.step(mdp, env.base_env.state, seat), "")
    if "help" in spec:
        motor = HelpPolicy(spec["help"], grid, mdp.soup_cooking_time, schedules,
                           threshold=spec.get("threshold", 4), circulate=spec.get("circulate", False))
        return lambda state, t, obs, avail: motor.step(state, seat, t)
    motor = KitchenPolicy(grid, mdp.soup_cooking_time, spec["role"], spec.get("circulate", False))
    return lambda state, t, obs, avail: (motor.step(state, seat), "")


def episode(env, seed, seat, ego, partner, nets, log, schedule):
    env.seed(seed)
    obs, _, avail = env.reset()
    assert env.agent_idx == 0
    mdp = env.base_env.mdp
    grid = tuple("".join(r) for r in mdp.terrain_mtx)
    cook_time = mdp.soup_cooking_time
    p = 1 - seat
    ego_bot = reset_bot(nets[0], ego, seat, env, schedule)
    if "legacy_noise" in partner:
        spec = partner["legacy_noise"]
        reliability = ReliabilityPartner("bot_p0.5", spec["dose"], seed ^ 0x33B5A55A, spec["model"])
        reliability.reset(mdp, env.base_env.state, p)
    else:
        partner_bot = reset_bot(nets[1], partner, p, env, ())
    delay = Delay(partner.get("model"), partner.get("dose", 0), seed ^ 0x8F3A7)
    initial_fallback = harness.SafeAgent.failures
    fs, cue_steps = [], 0
    drops, added_errors = 0, 0
    helper_prep = 0
    help_commit = False
    help_gaps = []
    for t in range(harness.EPISODE_LENGTH):
        before = env.base_env.state.to_dict()
        a = [None, None]
        reason = cue = ""
        for who in (0, 1):
            if who == seat:
                a[who], cue = ego_bot(before, t, obs, avail)
            elif "legacy_noise" in partner:
                orig, a[who], _, _, task = reliability.step(mdp, env.base_env.state, p, before, grid)
                reason = "prior_noise" if orig != a[who] else ""
            else:
                orig, _ = partner_bot(before, t, obs, avail)
                a[who], reason = delay.step(before, p, grid, orig, cook_time)
        actions = tuple(a)
        obs, _, _, done, info, avail = env.step([[ACTION_INDEX[k]] for k in actions])
        after = env.base_env.state.to_dict()
        events = tuple(task_event(infos) for infos in info["shaped_info_by_agent"])
        f = frame(t, before, after, actions, events, grid, cook_time, cue=cue)
        fs.append(f)
        if cue:
            cue_steps += 1
        if cue and held(before["players"][seat]) is None and held(after["players"][seat]) == "onion":
            help_commit = True
            help_gaps.append(t)
        if help_commit and events[seat] == "PLACEMENT_IN_POT":
            helper_prep += 1
            help_commit = False
        if help_commit and held(after["players"][seat]) != "onion":
            help_commit = False
        if reason and orig != actions[p]:
            drops += 1
            added_errors += f.details[p]["suspected"]
        log.write(json.dumps(dict(
            seed=seed, step=t, ego_seat=seat, state=before, next_state=after, events=events,
            intended_joint_action=[orig if i == p else a[i] for i in (0, 1)],
            executed_joint_action=actions, ego_cue=cue, partner_manipulation=reason,
            sparse_reward=int(sum(info["sparse_r_by_agent"])),
        ), separators=(",", ":")) + "\n")
        if done[0]:
            break
    ego_profile, _, _ = profile(fs, grid, cook_time, seat)
    partner_profile, _, _ = profile(fs, grid, cook_time, p)
    row = dict(
        seed=seed, seat=seat, reward=float(info["episode"]["ep_sparse_r"]), actions_changed=drops,
        introduced_errors=added_errors, cue_steps=cue_steps, prep_join=helper_prep, help_acquisitions=len(help_gaps),
        safe_fallbacks=harness.SafeAgent.failures-initial_fallback,
    )
    return row | {f"{key}_{k}": x for key, summary in (("ego", ego_profile), ("partner", partner_profile))
                  for k, x in summary.items()}


def chunk(job):
    c, anchor, partner, seat, seeds, output = job
    path = output / "chunks" / f"{anchor}__{partner}__{seat}__{seeds[0]}"
    if path.is_dir():
        return path / "episodes.csv"
    tmp = path.with_name(path.name + ".partial")
    tmp.mkdir(exist_ok=True)
    e = c["egos"][anchor]
    q = c["partners"][partner]
    env = harness.make_env(c["layout"], seed=seeds[0])
    nets = load_network(e), load_network(q)
    rows = []
    schedule_by_seed = c.get("schedules", {}).get(str(seat), {})
    try:
        with gzip.open(tmp / "trace.jsonl.gz", "wt", compresslevel=3) as log:
            for seed in seeds:
                schedule = schedule_by_seed.get(str(seed), ())
                r = episode(env, seed, seat, e, q, nets, log, schedule)
                rows.append(dict(layout=c["layout"], ego=anchor, partner=partner, group=q["group"],
                                 family=q.get("family", partner),
                                 trace=str((path / "trace.jsonl.gz").relative_to(output)), **r))
    finally:
        env.close()
    pd.DataFrame(rows).fillna(0).to_csv(tmp / "episodes.csv", index=False)
    tmp.rename(path)
    print(f"{anchor} {partner} seat={seat} seeds={seeds[0]}..{seeds[-1]}", flush=True)
    return path / "episodes.csv"


def validate_join(out, config, results):
    rows = pd.concat((pd.read_csv(x) for x in results), ignore_index=True).fillna(0)
    cols = ["ego", "partner", "seat", "seed"]
    keys = set(rows[cols].itertuples(index=False, name=None))
    expected = set(product(config["egos"], config["partners"], config["seats"], config["seeds"]))
    if len(rows) != len(keys) or keys != expected:
        raise RuntimeError("The completed chunks do not match the requested conditions")
    tmp = out / "episodes.csv.partial"
    rows.to_csv(tmp, index=False)
    tmp.replace(out / "episodes.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit-seeds", type=int)
    parser.add_argument("--limit-partners", type=int)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    c = json.loads(a.config.read_text())
    yaml_path = None
    if c.pop("official_reference", False):
        verified, yaml_path = reference(c["layout"])
        c["partners"] = verified | c.get("partners", {})
    if a.limit_partners:
        c["partners"] = dict(list(c["partners"].items())[:a.limit_partners])
    seeds = list(range(c["seed_start"], c["seed_start"] + c["seed_count"]))
    c["seeds"] = seeds[:a.limit_seeds]
    revisions = {"s2_repo": git_revision("."), "zsceval": git_revision(Path(harness.__file__).parent / "external/ZSC-Eval")}
    artifacts = {yaml_path: sha256_file(Path(yaml_path))} if yaml_path else {}
    for spec in list(c["egos"].values()) + list(c["partners"].values()):
        for k in ("actor", "config"):
            if k in spec:
                p = Path(harness.POOL) / spec[k]
                artifacts[str(p)] = sha256_file(p)
    source = Path(__file__).parent
    code_paths = [source / name for name in ("run.py", "agents.py", "observations.py", "routes.py")]
    code_paths += [source.parent / name for name in ("evaluate.py", "human.py", "metrics.py")]
    code_paths.extend((source.parents[1] / "harness.py", source.parents[1] / "human_roles.py"))
    code = {str(p.relative_to(Path.cwd())): sha256_file(p) for p in code_paths}
    identity = dict(config=c, artifacts=artifacts, revisions=revisions, code=code)
    a.out.mkdir(parents=True, exist_ok=a.resume)
    keyfile = a.out / "provenance.json"
    if a.resume:
        if not keyfile.exists() or json.loads(keyfile.read_text())["identity"] != identity:
            raise ValueError("Resume requires the original code, config and checkpoint hashes")
    else:
        keyfile.write_text(json.dumps(dict(
            identity=identity, host=socket.gethostname(), python=sys.executable, torch=torch.__version__,
            command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        ), indent=2) + "\n")
        (a.out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
    (a.out / "chunks").mkdir(exist_ok=True)
    step = c.get("chunk_seeds", 8)
    jobs = [(c, ego, partner, seat, c["seeds"][i:i+step], a.out)
            for ego, partner, seat, i in product(c["egos"], c["partners"], c["seats"], range(0, len(c["seeds"]), step))]
    if not jobs or a.workers < 1:
        parser.error("Select at least one job and one worker")
    # Avoid concurrent writes when initializing a layout's cached planner.
    results = [chunk(jobs[0])]
    if a.workers == 1:
        results.extend(map(chunk, jobs[1:]))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            results.extend(pool.map(chunk, jobs[1:]))
    validate_join(a.out, c, results)
    print(f"{len(results)} completed chunks", flush=True)


if __name__ == "__main__":
    main()
