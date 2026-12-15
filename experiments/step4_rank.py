"""Evaluate frozen egos against four pools using paired 400-step episodes."""
import argparse
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import zlib
from functools import lru_cache
from itertools import product
from pathlib import Path

from s2_collect import LAYOUTS, METHODS, partner_spec, timestamp
from s2_refine import record

BASE = Path(__file__).resolve().parent
CAL = BASE / "results/s2_20261214"
OUT = BASE / "results/step4_20261214/ranking"
POOLS = ["R", "Stochastic", "Reactive", "S5"]
FIELDS = ["layout", "method", "ego_seed", "ego_pos", "rep", "pool", "member",
          "episode_seed", "reward", "finished_at"]


@lru_cache()
def settings():
    config = json.loads((CAL / "frozen.json").read_text())["settings"]
    selected = json.loads((CAL / "primary.json").read_text())
    config[selected["layout"]][selected["group"]] = selected["params"]
    return config


@lru_cache()
def specification(layout, pool, rep):
    from pools import reference_pool
    if pool == "R":
        members = reference_pool(layout)
        name = sorted(members)[rep]
        return members[name], name
    if pool == "S5":
        from s5_bc import partner_spec as s5_partner
        return s5_partner(layout), "human_bc"
    return partner_spec(layout, pool, settings()[layout][pool]), pool


def run(job):
    import harness
    from pools import ego_spec
    layout, method, seed, pos, rep, pool = job
    ego = ego_spec(layout, method, seed)
    partner, member = specification(layout, pool, rep)
    episode_seed = zlib.crc32(f"group15-ranking-v1/{layout}/{seed}/{pos}/{rep}".encode())
    row, = harness.run_pair(layout, ego, partner, pos, 1, seed=episode_seed, paired_seed=True)
    reward = row["reward"]
    if reward < 0 or reward != 20 * (row["ego_delivery"] + row["partner_delivery"]):
        raise ValueError(f"Delivery/reward mismatch: {job}")
    return (*job, member, episode_seed, reward, timestamp())


def load_done(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    done = set()
    with path.open() as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError(f"Invalid header in {path}")
        for r in rows:
            key = (r["layout"], r["method"], int(r["ego_seed"]), int(r["ego_pos"]), int(r["rep"]), r["pool"])
            if key in done or not r["finished_at"] or not (float(r["reward"]) >= 0):
                raise ValueError(f"Invalid row {key}")
            done.add(key)
    return done


def collect(pools, workers):
    from pools import POOL
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(product(LAYOUTS, METHODS + ["traj"], range(1, 6), (0, 1), range(20), POOLS))
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = [CAL / "frozen.json", CAL / "primary.json", BASE / "runtime_assets.sha256",
                  BASE / "step4_rank.py", BASE / "s2_collect.py"]
        for layout in LAYOUTS:
            inputs.append(Path(POOL) / layout / "hsp/s1/hsp/benchmarks-s20.yml")
        record(OUT / "protocol.json", dict(methods=METHODS + ["traj"], pools=POOLS,
               design="3 layouts x 7 methods x 5 ego seeds x 2 seats x 20 replicates x 4 pools",
               R_assignment="all 20 members sorted by name, one per replicate",
               combined_S2="equal weight stochastic and reactive",
               rng="crc32(group15-ranking-v1/layout/ego_seed/ego_pos/rep)",
               inputs={p.relative_to(BASE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}))
        path = OUT / "episodes.csv"
        done = load_done(path)
        if not done.issubset(set(jobs)):
            raise ValueError("Unexpected episode in ranking output")
        todo = [j for j in jobs if j not in done and j[-1] in pools]
        print(timestamp(), len(todo), "remaining in selected pools", flush=True)
        if not todo:
            return
        with path.open("a", newline="") as f, mp.get_context("spawn").Pool(workers) as pool:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(FIELDS)
            for i, row in enumerate(pool.imap_unordered(run, todo, chunksize=3), 1):
                writer.writerow(row)
                f.flush()
                if i % 500 == 0 or i == len(todo):
                    print(timestamp(), i, "/", len(todo), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pools", nargs="+", choices=POOLS, default=POOLS)
    args = parser.parse_args()
    collect(args.pools, args.workers)
