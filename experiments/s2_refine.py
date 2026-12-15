"""One predeclared random1 calibration refinement, using the same episode seeds as v1."""
import argparse
import fcntl
import hashlib
import json
import os
from itertools import product
from pathlib import Path

from s2_collect import (PROTOCOL, calibration_scores, collect_plan, encode, jobs,
                        member_preferences, read_done, timestamp)

LAYOUT, GROUP = "random1", "Stochastic"
GRID = [dict(onion=h, dish=2*h, unknown_hazard=0.04, opposite_probability=q)
        for h, q in product((0.01, 0.02, 0.04), (0.5, 1.0))]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, data):
    if path.exists():
        old = json.loads(path.read_text())
        comparison = dict(old)
        comparison.pop("finished_at")
        if comparison != data:
            raise ValueError(f"Run metadata changed at {path}")
        return old
    data["finished_at"] = timestamp()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)
    return data


def refinement(directory, workers):
    base_path = directory / "frozen.json"
    base = json.loads(base_path.read_text())
    previous = base["settings"][LAYOUT][GROUP]
    original_score, = [s["ratio"] for s in base["scores"] if s["layout"] == LAYOUT and
                       s["group"] == GROUP and s["settings"] == previous]
    inputs = [Path(__file__), Path(__file__).with_name("harness.py"),
              Path(__file__).with_name("s2_collect.py"), base_path,
              directory / "noise_ceiling.csv", directory / "human_metrics.csv"]
    record(directory / "protocol_recovery.json",
           dict(grid=GRID, inputs={p.name: digest(p) for p in inputs}, layout=LAYOUT,
                group=GROUP, member_preferences=member_preferences(LAYOUT), baseline_sr=original_score,
                select="minimum calibration SR ratio <= 1 and strictly below baseline; numeric grid order breaks ties"))
    plan = []
    for job in jobs("calibrate"):
        if not (job["group"] == GROUP and job["layout"] == LAYOUT and job["settings"] == encode(previous)):
            continue
        for params in GRID:
            j = dict(job, settings=encode(params), hazard=params["onion"])
            j["job_id"] = job["job_id"].rsplit("/", 1)[0] + "/" + j["settings"]
            plan.append(j)
    rows = directory / "calibrate_recovery.csv"
    collect_plan("calibrate_recovery", rows, plan, workers)
    if {j["job_id"] for j in plan} != read_done(rows) or len(plan) != 576:
        raise ValueError("Incomplete refinement calibration")
    scores = calibration_scores(rows, directory / "human_metrics.csv", directory / "noise_ceiling.csv")
    best = min(scores, key=lambda s: (s["ratio"], GRID.index(s["settings"])))
    use = best["ratio"] <= 1 and best["ratio"] < original_score
    primary = record(directory / "primary.json",
                     dict(protocol=PROTOCOL, layout=LAYOUT, group=GROUP, use_recovery=use,
                          params=best["settings"] if use else previous, scores=scores,
                          baseline_sr=original_score, base_frozen_sha256=digest(base_path),
                          calibrate_recovery_sha256=digest(rows)))
    print("Locked primary", primary["finished_at"], primary["params"], flush=True)
    if use:
        base["settings"][LAYOUT][GROUP] = primary["params"]
        plan = [j for j in jobs("validate", base) if j["layout"] == LAYOUT and j["group"] == GROUP]
        collect_plan("validate_recovery", directory / "validate_recovery.csv", plan, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    with (args.directory / ".refine.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        refinement(args.directory, args.workers)
