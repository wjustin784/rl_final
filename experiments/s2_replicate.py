"""Independent, fixed-size replication of the frozen primary S2 partner validation."""
import argparse
import fcntl
import json
import zlib
from itertools import product
from pathlib import Path

import pandas as pd

from s2_collect import GROUPS, LAYOUTS, METHODS, VAL_SEEDS, collect_plan, encode
from s2_refine import digest, record
from s2_validate import CORE, REF_FILES, RESULTS, atomic_csv, reference, tier_table

SOURCE = RESULTS / "s2_20261214"
TARGET = RESULTS / "step4_20261214/replication"
DOMAIN = "role-switch-independent-replication-20261214"
N_REPS = 16


def make_plan(settings):
    for layout, method, seed, pos, rep in product(LAYOUTS, METHODS, VAL_SEEDS, (0, 1), range(N_REPS)):
        trial = f"{DOMAIN}/{layout}/{method}/{seed}/{pos}/{rep}"
        episode_seed = zlib.crc32(trial.encode())
        for group in GROUPS:
            params = settings[layout][group]
            yield dict(stage="replication", layout=layout, group=group, settings=encode(params),
                       ego=method, ego_seed=seed, ego_pos=pos, rep=rep, episode_seed=episode_seed,
                       partner=f"{group}_r{rep}", hazard=params["onion"],
                       job_id=f"{trial}/{group}/{encode(params)}")


def replicate(workers):
    reference(SOURCE)
    primary = json.loads((SOURCE / "primary.json").read_text())
    settings = json.loads((SOURCE / "frozen.json").read_text())["settings"]
    settings[primary["layout"]][primary["group"]] = primary["params"]
    plan = list(make_plan(settings))
    previous_seeds = set(pd.read_csv(SOURCE / "validate.csv", usecols=["episode_seed"]).episode_seed)
    seeds = {j["episode_seed"] for j in plan}
    if len(plan) != 2304 or len(seeds) != 1152 or seeds & previous_seeds:
        raise RuntimeError("Expected 1152 distinct new trials, each paired across S2 arms.")

    sources = [SOURCE / f for f in ("frozen.json", "primary.json", "primary_result.json", *REF_FILES)]
    sources += [Path(__file__), Path(__file__).with_name("s2_validate.py"),
                Path(__file__).with_name("s2_collect.py"), Path(__file__).with_name("harness.py")]
    manifest = dict(domain=DOMAIN, repeats=N_REPS, ego_seeds=list(VAL_SEEDS), episode_count=len(plan),
                    settings=settings, metrics=list(CORE), gate="ratio <= 1 for all 9 cells per partner",
                    inputs={p.name: digest(p) for p in sources}, coupling="same seed in both arms")
    record(TARGET / "protocol.json", manifest)
    path = TARGET / "episodes.csv"
    collect_plan("replication", path, plan, workers)
    episodes = pd.read_csv(path, keep_default_na=False)
    expected = {j["job_id"]: j for j in plan}
    if set(episodes.job_id) != set(expected) or len(episodes) != len(expected):
        raise ValueError("Replication episode inventory does not match the predeclared plan.")
    for row in episodes.itertuples(index=False):
        if any(getattr(row, key) != value for key, value in expected[row.job_id].items()):
            raise ValueError(f"Incorrect replication metadata at {row.job_id}")
        if not all(len(actions) == 400 and set(actions) <= set("sim")
                   for actions in (row.acts_partner, row.acts_ego)):
            raise ValueError(f"Invalid 400-step trace at {row.job_id}")
    table = tier_table(SOURCE, episodes)
    atomic_csv(table, TARGET / "tiers.csv")
    core = table[table.tier == 1]
    counts = core.ratio.le(1).groupby(core.group).sum().astype(int).to_dict()
    result = record(TARGET / "result.json", dict(core_pass=counts, total_episodes=len(episodes),
                    original_core_pass=json.loads((SOURCE / "primary_result.json").read_text())["core_pass"],
                    sha256={p.name:digest(p) for p in [TARGET / "protocol.json", path, TARGET / "tiers.csv"]}))
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    TARGET.mkdir(parents=True, exist_ok=True)
    with (TARGET / ".replication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replicate(args.workers)
