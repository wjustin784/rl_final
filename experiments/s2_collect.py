"""Run and freeze SR-only calibration before collecting held-out S2 validation data."""
import argparse
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import zlib
from datetime import datetime
from functools import lru_cache
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

from partner_likeness import CAL_SEEDS, FIELDS, LAYOUTS, METHODS, OUT, VAL_SEEDS

GROUPS = ("Stochastic", "Reactive")
BASE = {"random1": 0.04, "random3": 0.08, "unident_s": 0.08}
# Fixed before the new calibration or validation. Scales are ranked on calibration SR only.
ONION_HAZARDS = (0.01, 0.02, 0.04, 0.08)
GAINS = (0.05, 0.2, 0.5, 1.0)
CAL_REPS, VAL_REPS = 4, 4
EXTRA_FIELDS = ["rep", "episode_seed", "job_id", "finished_at", "settings", "trigger_log"]
PROTOCOL = "role-switch-v1"


def timestamp():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def options(layout, group):
    h = BASE[layout]
    base = {"unknown_hazard": h, "onion": h, "dish": h}
    if group == "Reactive":
        return [dict(base, gain=g) for g in GAINS]
    if layout == "random1":
        return [dict(base, onion=o, dish=2 * o) for o in ONION_HAZARDS]
    return [base]


@lru_cache()
def member_preferences(layout):
    # Only measured role events of R paired with calibration egos identify members.
    # Classification uses their relative onion share; the tails can both be onion-leaning.
    from collections import defaultdict
    import math

    shares = defaultdict(list)
    with (OUT / "agent_metrics_B.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["layout"] == layout and r["group"] == "R" and r["who"] == "partner"
                    and int(r["ego_seed"]) in CAL_SEEDS and r["onion_share"]):
                value = float(r["onion_share"])
                if math.isfinite(value):
                    shares[r["partner"]].append(value)
    # A member with no recorded task event has an undefined role preference.
    # It remains in R and in all background switches, but is never a directed target.
    if len(shares) < 10:
        raise ValueError(f"{layout}: insufficient members with measurable role preferences")
    ordered = sorted(shares, key=lambda member: (sum(shares[member]) / len(shares[member]), member))
    return {"dish": ordered[:5], "onion": ordered[-5:]}


def partner_spec(layout, group, settings):
    from pools import reference_pool

    reference = reference_pool(layout)
    if group == "R":
        return reference[settings["member"]]
    if group not in GROUPS and group != "Symmetric":
        raise ValueError(group)
    names = list(reference)
    spec = dict(switch=[reference[k] for k in names], names=names, settings=settings)
    if group == "Reactive" or "opposite_probability" in settings:
        spec["candidates"] = {side: [names.index(k) for k in members]
                              for side, members in member_preferences(layout).items()}
    return spec


def stages(stage, frozen=None):
    for layout in LAYOUTS:
        if stage == "validate":
            from pools import reference_pool
            for member in reference_pool(layout):
                yield layout, "R", {"member": member}
        for group in GROUPS:
            if stage == "validate":
                yield layout, group, frozen["settings"][layout][group]
            else:
                candidates = options(layout, group)
                if stage == "pilot":
                    candidates = candidates[:1]
                for settings in candidates:
                    yield layout, group, settings
        if stage == "calibrate" and layout == "random1":
            h = BASE[layout]
            yield layout, "Symmetric", dict(unknown_hazard=h, dish=h, onion=h)


def jobs(stage, frozen=None):
    for layout, group, settings in stages(stage, frozen):
        seeds = VAL_SEEDS if stage == "validate" else CAL_SEEDS
        repeats = VAL_REPS if stage == "validate" else CAL_REPS
        if group == "R":
            repeats = 1
        egos = product(METHODS, seeds, (0, 1), range(repeats))
        if stage == "pilot":
            egos = [("sp", 1, 0, 0), ("fcp", 2, 1, 0)]
        for method, seed, pos, rep in egos:
            # Common exogenous RNG seed across mechanisms, candidates and static members.
            trial = f"{PROTOCOL}/{stage}/{layout}/{method}/{seed}/{pos}/{rep}"
            params = encode(settings)
            yield dict(stage=stage, layout=layout, group=group, settings=params, ego=method,
                       ego_seed=seed, ego_pos=pos, rep=rep, episode_seed=zlib.crc32(trial.encode()),
                       partner=settings.get("member", f"{group}_r{rep}"),
                       hazard=settings.get("onion", ""), job_id=f"{trial}/{group}/{params}")


@lru_cache()
def _spec(layout, group, params):
    return partner_spec(layout, group, json.loads(params))


def run_episode(job):
    from harness import run_pair
    from pools import ego_spec
    row, = run_pair(job["layout"], ego_spec(job["layout"], job["ego"], job["ego_seed"]),
                    _spec(job["layout"], job["group"], job["settings"]), job["ego_pos"], 1,
                    seed=job["episode_seed"], log=True, paired_seed=True)
    if len(row["acts_ego"]) != 400 or len(row["acts_partner"]) != 400:
        raise ValueError(f"Incomplete episode: {job['job_id']}")
    for key in ("reward", "events", "acts_ego", "acts_partner", "switches"):
        job[key] = row[key]
    return dict(job, finished_at=timestamp(), trigger_log=row.get("trigger_log", "[]"))


def read_done(path):
    if not path.exists() or not path.stat().st_size:
        return set()
    with path.open() as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS + EXTRA_FIELDS:
            raise ValueError(f"{path}: CSV format mismatch")
        done = set()
        for row in reader:
            if (row["job_id"] in done or row["trigger_log"] is None or
                    len(row["acts_partner"]) != 400 or len(row["acts_ego"]) != 400):
                raise ValueError(f"{path}: incomplete or duplicate row {reader.line_num}")
            done.add(row["job_id"])
        return done


def save_protocol(output):
    from pools import POOL

    root = Path(__file__).resolve().parent
    manifest = {
        "protocol": PROTOCOL,
        "grid": {layout: {g: options(layout, g) for g in GROUPS} for layout in LAYOUTS},
        "calibration_seeds": CAL_SEEDS, "validation_seeds": VAL_SEEDS,
        "calibration_reps": CAL_REPS, "validation_reps": VAL_REPS,
        "directed_members": {layout: member_preferences(layout) for layout in LAYOUTS},
        "inputs": {}
    }
    inputs = [output / "human_metrics.csv", output / "noise_ceiling.csv",
              OUT / "agent_metrics_B.csv", root / "harness.py", root / "s2_collect.py"]
    inputs.extend(sorted(Path(POOL).rglob("*.pt")))
    inputs.extend(Path(POOL) / layout / "hsp/s1/hsp/benchmarks-s20.yml" for layout in LAYOUTS)
    for path in inputs:
        key = os.path.relpath(path.resolve(), root)
        manifest["inputs"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
    path = output / "protocol.json"
    if path.exists():
        prior = json.loads(path.read_text())
        prior.pop("created_at")
        if encode(prior) != encode(manifest):
            raise ValueError("Run inputs differ from protocol.json; use a new output directory")
        return
    manifest["created_at"] = timestamp()
    tmp = output / ".protocol.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, path)


def collect(stage, output, workers):
    frozen = json.loads((output / "frozen.json").read_text()) if stage == "validate" else None
    if stage == "calibrate":
        save_protocol(output)
    plan = list(jobs(stage, frozen))
    collect_plan(stage, output / f"{stage}.csv", plan, workers)


def collect_plan(stage, rows, plan, workers):
    completed = read_done(rows)
    planned = {j["job_id"] for j in plan}
    if not completed.issubset(planned):
        raise ValueError(f"{rows}: contains episodes outside the current protocol")
    todo = [j for j in plan if j["job_id"] not in completed]
    print(f"{timestamp()}  {stage}: {len(todo)}/{len(plan)} pending", flush=True)
    if not todo:
        return
    with rows.open("a", newline="") as stream, mp.get_context("spawn").Pool(workers) as pool:
        writer = csv.DictWriter(stream, fieldnames=FIELDS + EXTRA_FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(run_episode, todo), len(completed) + 1):
            writer.writerow(row)
            stream.flush()
            if i % 100 == 0 or i == len(plan):
                print(f"{timestamp()}  {stage}: {i}/{len(plan)}", flush=True)


def calibration_scores(rows, human_path, ceiling_path):
    import numpy as np
    import pandas as pd
    from human_likeness import side_of, switch_rate
    from s2_validate import median_distance

    df = pd.read_csv(rows, keep_default_na=False).sort_values("job_id").reset_index(drop=True)
    h = pd.read_csv(human_path, usecols=["layout", "unit", "SR"])
    c = pd.read_csv(ceiling_path)
    # Each candidate sees the same 300 half-human draws within its layout.
    scores = []
    for (layout, group, settings), d in df.groupby(["layout", "group", "settings"]):
        sr = []
        for events in d.events:
            mine = [(t, side_of(event)) for t, player, event in json.loads(events) if player == 1]
            sr.append(switch_rate(mine, 1, 401))
        ceiling = c.loc[c.layout.eq(layout) & c.metric.eq("SR"), "ceiling_p95"].item()
        ratio = median_distance(h, layout, "SR", sr) / ceiling
        if not np.isfinite(ratio):
            raise ValueError(f"Non-finite SR ratio for {layout}/{group}/{settings}")
        scores.append(dict(layout=layout, group=group, settings=json.loads(settings),
                           n=int(np.isfinite(sr).sum()), ratio=float(ratio)))
    return scores


def freeze(output, human_path, ceiling_path):
    rows = output / "calibrate.csv"
    expected = {job["job_id"] for job in jobs("calibrate")}
    if read_done(rows) != expected:
        raise ValueError("Complete every calibration candidate before freezing")
    scores = calibration_scores(rows, human_path, ceiling_path)
    result = {}
    for layout, group in product(LAYOUTS, GROUPS):
        # In an exact tie, prefer lower hazard / gain using the predeclared numeric order.
        order = options(layout, group)
        winners = [s for s in scores if s["layout"] == layout and s["group"] == group]
        best = min(winners, key=lambda s: (s["ratio"], order.index(s["settings"])))
        result.setdefault(layout, {})[group] = best["settings"]
    artifact = dict(protocol=PROTOCOL, calibration_sha256=hashlib.sha256(rows.read_bytes()).hexdigest(),
                    human_sha256=hashlib.sha256(human_path.read_bytes()).hexdigest(),
                    ceiling_sha256=hashlib.sha256(ceiling_path.read_bytes()).hexdigest(),
                    scores=scores, settings=result)
    target = output / "frozen.json"
    if target.exists():
        old = json.loads(target.read_text())
        old.pop("finished_at")
        if old != artifact:
            raise ValueError("Frozen parameters already exist for a different calibration")
        return
    artifact["finished_at"] = timestamp()
    temp = output / ".frozen.tmp"
    temp.write_text(json.dumps(artifact, indent=2))
    os.replace(temp, target)
    print(timestamp(), "Frozen settings", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "calibrate", "freeze", "validate"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--human", type=Path)
    parser.add_argument("--ceiling", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / ".collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "freeze":
            freeze(args.out_dir, args.human or args.out_dir / "human_metrics.csv",
                   args.ceiling or args.out_dir / "noise_ceiling.csv")
        else:
            collect(args.stage, args.out_dir, args.workers)


if __name__ == "__main__":
    main()
